"""Core audio pipeline for 粗制版大肥鱼声线翻唱工具 (crude dafeiyu voice cover tool).

Stages: decode -> optional Demucs vocal/instrumental separation -> RVC voice
conversion (selectable voice model) -> envelope alignment -> cleanup ->
convolution reverb -> remix over the original instrumental -> loudness ->
artifact report.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, correlate, fftconvolve, sosfilt

# 模型（ContentVec / Demucs）均已缓存在本地，禁止 HuggingFace 联网检查，避免离线时卡住
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"
APPLIO_DIR = Path(r"D:/AI唱歌/tools/Applio")
SR = 44100
MAX_SECONDS = 300
MAX_BYTES = 60 * 1024 * 1024

# 可切换的声线模型注册表（均为 RVC v2 + ContentVec + RMVPE + HiFi-GAN）
MODELS = {
    "feiyu": {
        "label": "飞鱼声线 FeiyuVoice-RVC v1",
        "short": "FeiyuVoice v1",
        "path": Path(r"D:/AI唱歌/models/feiyuvoice-rvc/FeiyuVoice-RVC-v1.pth"),
        "index": Path(r"D:/AI唱歌/models/feiyuvoice-rvc/FeiyuVoice-RVC-v1.index"),
        "index_rate": 0.30,
        "protect": 0.33,
        "desc": "40 kHz · RVC v2 · index 0.30 · 原实验室默认声线",
    },
    "dafeiyu": {
        "label": "大肥鱼 RVC 演唱版 v1",
        "short": "大肥鱼 RVC v1",
        "path": Path(r"D:/AI唱歌/models/dafeiyu-singing-rvc-v1/dafeiyu-singing-rvc-v1.pth"),
        "index": Path(r"D:/AI唱歌/models/dafeiyu-singing-rvc-v1/dafeiyu-singing-rvc-v1.index"),
        "index_rate": 0.25,
        "protect": 0.33,
        "desc": "48 kHz · RVC v2 · 300 轮 · YinZilu / 尹紫鹭幻想社（CC BY-NC 4.0）",
    },
}
DEFAULT_MODEL = "feiyu"

REVERB_PRESETS = {
    "dry": {"label": "干声", "rt60": 0.0, "wet": 0.0, "predelay": 0.0,
            "desc": "不加混响，保留换声原貌"},
    "room": {"label": "小房间", "rt60": 0.55, "wet": 0.20, "predelay": 0.012,
             "desc": "短促反射，贴耳私密"},
    "plate": {"label": "板式", "rt60": 1.15, "wet": 0.26, "predelay": 0.020,
              "desc": "明亮密集，流行人声常用"},
    "hall": {"label": "大厅", "rt60": 2.1, "wet": 0.32, "predelay": 0.030,
             "desc": "宽阔空间，适合抒情段落"},
    "cathedral": {"label": "教堂", "rt60": 3.2, "wet": 0.38, "predelay": 0.040,
                  "desc": "长尾扩散，空灵氛围"},
}

_convert_lock = threading.Lock()
_converter = None
_converter_error = None
_engine_ready = False


def _setup_applio():
    if str(APPLIO_DIR) not in sys.path:
        sys.path.insert(0, str(APPLIO_DIR))
    os.chdir(str(APPLIO_DIR))


_FRAME_BUCKET = 512


def _patch_synthesizer_buckets():
    """XPU 上 oneDNN 会按输入帧数 JIT 编译卷积核（每个新长度约 5 秒）。
    把合成器输入帧数补齐到 512 帧的整数倍，让长音频的各分块复用同一组已编译卷积核。"""
    import torch
    from backend.architectures.rvc.synthesizers import Synthesizer

    if getattr(Synthesizer.infer, "_bucket_patched", False):
        return
    orig = Synthesizer.infer

    def infer(self, phone, phone_lengths, pitch=None, nsff0=None, sid=None,
              rate=None, skip_head=None, decoder_fp16=False):
        frames = phone.shape[1]
        target = ((frames + _FRAME_BUCKET - 1) // _FRAME_BUCKET) * _FRAME_BUCKET
        if target == frames or rate is not None or skip_head is not None:
            return orig(self, phone, phone_lengths, pitch, nsff0, sid, rate,
                        skip_head, decoder_fp16)
        pad = target - frames
        phone_p = torch.cat(
            [phone, phone.new_zeros((phone.shape[0], pad, phone.shape[2]))], dim=1
        )
        lengths_p = phone_lengths + pad
        pitch_p = (torch.cat([pitch, pitch.new_zeros((pitch.shape[0], pad))], dim=1)
                   if pitch is not None else None)
        nsff0_p = (torch.cat([nsff0, nsff0.new_zeros((nsff0.shape[0], pad))], dim=1)
                   if nsff0 is not None else None)
        o, x_mask, others = orig(self, phone_p, lengths_p, pitch_p, nsff0_p, sid,
                                 rate, skip_head, decoder_fp16)
        per_frame = o.shape[2] // target
        return o[:, :, :frames * per_frame], x_mask[:, :, :frames], others

    infer._bucket_patched = True
    Synthesizer.infer = infer


def _patch_xpu_noise_convs(net_g):
    """XPU 上 Conv1d(1→C, 大步长) 的输出会乱序（noise_convs），改为在 CPU 上用同权重计算。
    输入只有 1 个通道，CPU 计算量极小，结果与 CPU 推理一致。"""
    import torch

    dec = getattr(net_g, "dec", None)
    for conv in getattr(dec, "noise_convs", []):
        if getattr(conv, "_cpu_patched", False):
            continue
        weight = conv.weight.detach().cpu()
        bias = conv.bias.detach().cpu() if conv.bias is not None else None
        stride, padding = conv.stride[0], conv.padding[0]
        dilation, groups = conv.dilation[0], conv.groups

        def forward(x, _w=weight, _b=bias, _s=stride, _p=padding, _d=dilation, _g=groups):
            out = torch.nn.functional.conv1d(
                x.detach().cpu(), _w, _b, stride=_s, padding=_p, dilation=_d, groups=_g
            )
            return out.to(x.device)

        conv.forward = forward
        conv._cpu_patched = True


def _install_rvc_pipeline_patch():
    """替换 Applio 的分块推理流水线为无缝版本，修复长音频的“突然电音 / 断掉一帧”：
    1) 分块切点强制单调递增（去重/去掉回退切点），避免丢块或重复块；
    2) 每个分块多带 320 采样（20ms）送给 HuBERT，补足其卷积层每块固定的 1~2 帧丢帧，
       再把合成帧裁回与标称分块完全等长，消除接缝处 10~20ms 的缺帧/断帧；
    3) 相邻分块重叠 20ms 做线性交叉淡入淡出，消除拼接处的相位跳变与爆音。"""
    from backend.infer import pipeline as ap
    from backend.infer.pipeline import Pipeline, AudioProcessor

    if getattr(Pipeline.pipeline, "_vlab_patched", False):
        return
    import torch

    original_pipeline = Pipeline.pipeline

    def pipeline(self, model, net_g, sid, audio, pitch, f0_method, file_index, index_rate,
                 pitch_guidance, volume_envelope, version, protect, f0_autotune,
                 f0_autotune_strength, proposed_pitch, proposed_pitch_threshold,
                 audio_fullband=None, hsvc_clarity=True, embedded_index=None):
        if getattr(self, "is_hsvc", False):
            return original_pipeline(
                self, model, net_g, sid, audio, pitch, f0_method, file_index, index_rate,
                pitch_guidance, volume_envelope, version, protect, f0_autotune,
                f0_autotune_strength, proposed_pitch, proposed_pitch_threshold,
                audio_fullband=audio_fullband, hsvc_clarity=hsvc_clarity,
                embedded_index=embedded_index)
        import faiss
        from scipy import signal

        index = big_npy = None
        if file_index != "" and os.path.exists(file_index) and index_rate > 0:
            try:
                index = faiss.read_index(file_index)
                big_npy = index.reconstruct_n(0, index.ntotal)
            except Exception as error:
                print(f"An error occurred reading the FAISS index: {error}")
        active_embedded = embedded_index if (index is None and index_rate > 0) else None
        audio = signal.filtfilt(ap.bh, ap.ah, audio)
        n_samples = int(audio.shape[0])
        window = self.window
        t_pad, t_pad2 = self.t_pad, self.t_pad2

        # ---- 1) 切点：靠近每 t_center 网格的静音点，且严格递增
        opt_ts = []
        if n_samples > self.t_max:
            apad = np.pad(audio, (window // 2, window // 2), mode="reflect")
            asum = np.zeros_like(audio)
            for i in range(window):
                asum += apad[i:i + n_samples]
            for t in range(self.t_center, n_samples, self.t_center):
                seg = asum[t - self.t_query:t + self.t_query]
                split = t - self.t_query + int(np.argmin(np.abs(seg)))
                split = (split // window) * window
                if split <= 0 or split >= n_samples:
                    continue
                if opt_ts and split <= opt_ts[-1] + window:
                    continue
                opt_ts.append(split)
        bounds = [0] + opt_ts + [n_samples]

        # ---- 2) 尾部多补 window+320 采样，保证每个分块都能带 320 额外上下文送入 HuBERT
        audio_pad = np.pad(audio, (t_pad, t_pad + window + 320), mode="reflect")
        p_len_global = audio_pad.shape[0] // window
        sid_t = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        if pitch_guidance:
            f0_coarse, f0_fine = self.get_f0(
                audio_pad, p_len_global, f0_method, pitch, f0_autotune,
                f0_autotune_strength, proposed_pitch, proposed_pitch_threshold)
            f0_coarse = f0_coarse[:p_len_global]
            f0_fine = f0_fine[:p_len_global]
            pitch_t = torch.tensor(f0_coarse, device=self.device).unsqueeze(0).long()
            pitchf_t = torch.tensor(f0_fine, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            pitch_t = pitchf_t = None

        ratio = float(self.tgt_sr) / 16000.0
        per_frame = int(round(self.tgt_sr / 100.0))
        fade_in = 320                                  # 20ms（16k 采样）交叉淡入淡出
        out = np.zeros(int(round(n_samples * ratio)), dtype=np.float32)
        cursor = 0
        for k in range(len(bounds) - 1):
            s, t = bounds[k], bounds[k + 1]
            chunk_end = t + t_pad2 + window + 320
            audio0 = audio_pad[s:chunk_end]
            n_orig = (t + t_pad2 + window - s) // window
            need_frames = audio0.shape[0] // window
            if pitch_guidance:
                start_frame = s // window
                sl = pitch_t[:, start_frame:start_frame + need_frames]
                slf = pitchf_t[:, start_frame:start_frame + need_frames]
                if sl.shape[1] < need_frames:
                    padn = need_frames - sl.shape[1]
                    sl = torch.cat([sl, sl[:, -1:].expand(-1, padn)], dim=1)
                    slf = torch.cat([slf, slf[:, -1:].expand(-1, padn)], dim=1)
            else:
                sl = slf = None
            chunk_wav = self.voice_conversion(
                model, net_g, sid_t, audio0, sl, slf, index, big_npy, index_rate,
                version, protect, embedded_index=active_embedded)
            need_samples = int(round(n_orig * per_frame))
            ch = np.asarray(chunk_wav, dtype=np.float32)
            if len(ch) < need_samples:
                ch = np.pad(ch, (0, need_samples - len(ch)))
            ch = ch[:need_samples]
            seg_s = 0 if k == 0 else max(0, s - fade_in)
            seg_e = n_samples if k == len(bounds) - 2 else min(n_samples, t + fade_in)
            i0 = max(0, int(round((seg_s - (s - t_pad)) * ratio)))
            i1 = min(len(ch), int(round((seg_e - (s - t_pad)) * ratio)))
            if i1 <= i0:
                continue
            seg = ch[i0:i1]
            seg_s_out = int(round(seg_s * ratio))
            seg_e_out = min(len(out), int(round(seg_e * ratio)))
            m = min(len(seg), seg_e_out - seg_s_out)
            if m <= 0:
                continue
            seg = seg[:m]
            if seg_s_out < cursor:
                ov = min(cursor - seg_s_out, m)
                if ov > 0:
                    w = (np.arange(ov, dtype=np.float32) + 1.0) / (ov + 1.0)
                    out[seg_s_out:seg_s_out + ov] = (
                        out[seg_s_out:seg_s_out + ov] * (1.0 - w) + seg[:ov] * w)
                    seg = seg[ov:]
                    seg_s_out += ov
            endp = min(len(out), seg_s_out + len(seg))
            out[seg_s_out:endp] = seg[:endp - seg_s_out]
            cursor = endp
        if volume_envelope != 1:
            out = AudioProcessor.change_rms(audio, self.sample_rate, out, self.tgt_sr, volume_envelope)
        audio_max = float(np.abs(out).max()) / 0.99
        if audio_max > 1:
            out = out / audio_max
        return out.astype(np.float32)

    pipeline._vlab_patched = True
    Pipeline.pipeline = pipeline


def _patch_voice_converter_models(VoiceConverter):
    """切换模型时 Applio 会重新加载 net_g，这里保证新加载的解码器也打上 XPU 卷积修复补丁。"""
    if getattr(VoiceConverter.get_vc, "_vlab_patched", False):
        return
    orig_get_vc = VoiceConverter.get_vc

    def get_vc(self, *args, **kwargs):
        orig_get_vc(self, *args, **kwargs)
        if getattr(self, "net_g", None) is not None:
            _patch_xpu_noise_convs(self.net_g)

    get_vc._vlab_patched = True
    VoiceConverter.get_vc = get_vc


def load_converter():
    """Load the RVC engine once (thread-safe); models are switched per job by path."""
    global _converter, _converter_error, _engine_ready
    if _converter is not None:
        return _converter
    with _convert_lock:
        if _converter is not None:
            return _converter
        try:
            _setup_applio()
            from backend.configs.config import inference_config
            from backend.infer.infer import VoiceConverter

            cfg = inference_config()
            cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max = (1, 6, 10, 20)
            import torch

            _install_rvc_pipeline_patch()
            if torch.xpu.is_available():
                cfg.device = "xpu"
                _patch_synthesizer_buckets()
            _patch_voice_converter_models(VoiceConverter)
            _converter = VoiceConverter(config=cfg)
            # 服务端常驻复用同一模型权重：屏蔽 Applio 每次转换后的模型释放，避免重复加载/编译
            _converter.cleanup_model = lambda: None
            if cfg.device == "xpu":
                _converter.get_vc(str(MODELS[DEFAULT_MODEL]["path"]), 0)
            _engine_ready = True
        except Exception as exc:  # pragma: no cover
            _converter_error = str(exc)
            raise
    return _converter


def engine_status():
    return {"ready": _engine_ready, "error": _converter_error}


def release_memory():
    """Release cached device/CPU memory after a job (keeps loaded model weights)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.xpu.is_available():
            torch.xpu.empty_cache()
    except Exception:
        pass


def warmup():
    try:
        load_converter()
    except Exception:
        pass


# ---------------------------------------------------------------- utilities

def _seg_to_float(seg) -> np.ndarray:
    """Convert a pydub segment's raw PCM to float32 in [-1, 1] (mono 1-D or interleaved (n, ch))."""
    width = seg.sample_width
    if width == 2:
        raw = np.frombuffer(seg.raw_data, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        # pydub 把 24-bit WAV 提升为 4 字节整型，必须按 int32 归一化
        raw = np.frombuffer(seg.raw_data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(seg.raw_data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        raw = v.astype(np.float32) / 8388608.0
    else:
        raw = (np.frombuffer(seg.raw_data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if seg.channels > 1:
        raw = raw.reshape(-1, seg.channels)
    return raw


def decode_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Decode any audio file to mono float32 at sr via pydub/ffmpeg."""
    from pydub import AudioSegment

    seg = AudioSegment.from_file(str(path))
    seg = seg.set_channels(1).set_frame_rate(sr)
    return _seg_to_float(seg)


def decode_stereo(path: Path, sr: int = SR) -> np.ndarray:
    """Decode any audio file to stereo float32 (n, 2) at sr via pydub/ffmpeg."""
    from pydub import AudioSegment

    seg = AudioSegment.from_file(str(path))
    if seg.channels != 2:
        seg = seg.set_channels(2)
    seg = seg.set_frame_rate(sr)
    return _seg_to_float(seg)


def probe_duration(path: Path) -> float:
    from pydub import AudioSegment

    try:
        return float(AudioSegment.from_file(str(path)).duration_seconds)
    except Exception:
        return 0.0


def decode_to_wav(src: Path, dst: Path, sr: int = SR) -> float:
    y = decode_audio(src, sr)
    sf.write(str(dst), y, sr, subtype="PCM_24")
    return len(y) / sr


def load_wav(path: Path, sr: int | None = None) -> np.ndarray:
    y, native = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr and native != sr:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=native, target_sr=sr)
    return y.astype(np.float32)


# ---------------------------------------------------------------- separation

_separator = None
_separator_lock = threading.Lock()


def _get_separator():
    """Load the Demucs htdemucs separator once (weights cached locally)."""
    global _separator
    if _separator is None:
        with _separator_lock:
            if _separator is None:
                import torch
                from demucs.api import Separator

                device = "xpu" if torch.xpu.is_available() else "cpu"
                _separator = Separator(model="htdemucs", device=device, progress=False)
    return _separator


def separate_vocal(stereo: np.ndarray, sr: int = SR, on_progress=None):
    """Split stereo (n, 2) audio into (vocals, no_vocals) stereo float32 arrays."""
    import torch

    sep = _get_separator()
    with _separator_lock:
        callback = None
        if on_progress is not None:
            def callback(arg):
                total = max(1, int(arg.get("audio_length", 1)))
                frac = min(1.0, max(0.0, float(arg.get("segment_offset", 0)) / total))
                on_progress(frac)
        sep.update_parameter(callback=callback)
        try:
            wav = torch.from_numpy(np.ascontiguousarray(stereo.T, dtype=np.float32))
            _, stems = sep.separate_tensor(wav, sr)
            vocals = stems["vocals"].detach().cpu().float().numpy().T.copy()
            inst = (stems["drums"] + stems["bass"] + stems["other"]).detach().cpu().float().numpy().T.copy()
        finally:
            sep.update_parameter(callback=None)
    return vocals, inst


def _level_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float32) ** 2)) + 1e-9))


def _active_rms_db(x: np.ndarray) -> float:
    import librosa

    mono = x if x.ndim == 1 else x.mean(axis=1)
    r = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    d = 20 * np.log10(np.maximum(r, 1e-9))
    active = d[d > np.percentile(d, 60)]
    if active.size == 0:
        return -120.0
    return float(np.mean(active))


def mix_with_bgm(vocal: np.ndarray, bgm: np.ndarray, sr: int = SR):
    """Lay the converted (reverbed) vocal over the original separated instrumental."""
    n = max(len(vocal), len(bgm))
    out = np.zeros((n, 2), dtype=np.float32)
    out[: len(bgm)] += bgm.astype(np.float32)
    rv = _active_rms_db(vocal)
    ri = _active_rms_db(bgm)
    if ri > -60.0 and rv > -60.0:
        gain_db = max(-24.0, min(24.0, (ri - 2.5) - rv))
        gain = 10 ** (gain_db / 20)
    else:
        gain = 1.0
    out[: len(vocal)] += vocal.astype(np.float32) * gain
    peak = float(np.max(np.abs(out))) + 1e-9
    if peak > 0.95:
        out *= 0.95 / peak
    return out, {"vocal_gain_db": round(20 * float(np.log10(gain)), 2),
                 "bgm_active_db": round(ri, 2), "vocal_active_db": round(rv, 2)}


# ---------------------------------------------------------------- conversion

def convert_vocal(src_wav: Path, dst_wav: Path, *, pitch: int = 0,
                  index_rate: float = 0.3, protect: float = 0.33,
                  model_id: str = DEFAULT_MODEL) -> None:
    model = MODELS.get(model_id) or MODELS[DEFAULT_MODEL]
    vc = load_converter()
    with _convert_lock:
        _setup_applio()
        vc.convert_audio(
            audio_input_path=str(src_wav),
            audio_output_path=str(dst_wav),
            model_path=str(model["path"]),
            index_path=str(model["index"]),
            pitch=int(pitch),
            f0_method="rmvpe",
            index_rate=float(index_rate),
            volume_envelope=1.0,
            protect=float(protect),
            embedder_model="contentvec",
            export_format="WAV",
        )


# ---------------------------------------------------------------- alignment

def _rms_env(y: np.ndarray, hop: int = 256) -> np.ndarray:
    import librosa
    e = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    return (e - e.mean()).astype(np.float32)


def warp_to_source(src: np.ndarray, voc: np.ndarray, sr: int = SR):
    """Robust constant-lag alignment for the converted vocal.

    The seam-safe chunked pipeline already preserves the source timeline exactly,
    so only a single global delay (if any) needs correcting.  A time-varying warp
    based on noisy envelope lags used to introduce audible wobble/glitches, so we
    now reject outliers and apply at most one constant shift.
    """
    hop = 256
    hop_s = hop / sr
    w = int(4.0 / hop_s)
    step = int(1.0 / hop_s)
    search = int(0.12 / hop_s)
    es, ev = _rms_env(src, hop), _rms_env(voc, hop)
    lags, quals = [], []
    for start in range(0, min(len(es), len(ev)) - w, step):
        a = es[start:start + w]
        b = ev[start:start + w]
        if np.std(a) < 1e-5 or np.std(b) < 1e-5:
            continue
        cc = correlate(b, a, mode="full")
        mid = len(a) - 1
        lo, hi = max(0, mid - search), min(len(cc), mid + search + 1)
        kbest = lo + int(np.argmax(cc[lo:hi]))
        q = cc[kbest] / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-9)
        lags.append((kbest - mid) * hop_s)
        quals.append(q)
    if len(lags) < 3:
        return voc, {"applied": False, "reason": "too short"}
    lags = np.array(lags)
    quals = np.array(quals)
    good = quals > 0.80
    if good.sum() < max(3, len(quals) // 10):
        return voc, {"applied": False, "reason": "low correlation"}
    lag = float(np.median(lags[good]))
    if abs(lag) < 0.004:
        return voc, {"applied": False, "lag_ms": round(lag * 1000, 2),
                     "reason": "already aligned"}
    shift = int(round(-lag * sr))
    if shift > 0:
        out = np.concatenate([np.zeros(shift, dtype=voc.dtype), voc])[: len(voc)]
    else:
        out = np.concatenate([voc[-shift:], np.zeros(-shift, dtype=voc.dtype)])
    return out, {"applied": True, "lag_ms": round(lag * 1000, 2)}


def sidechain_gate(src: np.ndarray, voc: np.ndarray, sr: int = SR):
    """Suppress model noise bursts where the source vocal is silent."""
    import librosa
    n = min(len(src), len(voc))
    src, voc = src[:n], voc[:n]
    r = librosa.feature.rms(y=src, frame_length=2048, hop_length=512)[0]
    db = 20 * np.log10(np.maximum(r, 1e-9))
    g = np.clip((db + 55.0) / 10.0, 0.0, 1.0)
    g = 0.06 + 0.94 * g
    k = max(1, int(0.030 * sr / 512))
    g = np.convolve(g, np.ones(k) / k, mode="same")
    g_s = np.interp(np.arange(len(voc)) / sr, np.arange(len(g)) * 512 / sr, g).astype(np.float32)
    out = voc * g_s[: len(voc)]
    sos = butter(2, 50, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, out).astype(np.float32)


def follow_source_envelope(src: np.ndarray, voc: np.ndarray, sr: int = SR):
    """让换声结果的短时响度跟随原唱干声包络（替代硬阈值门限）：
    - 原唱只有分离残留/静音时，把模型放大出来的幻觉噪声压回原唱电平甚至静音，
      消除安静段落突然冒出的“电音/杂音”；
    - 原唱气口、弱唱处输出随之平滑回落，不会像硬门限一样一刀切出“断帧”感；
    - 增益做快衰减/慢恢复平滑，避免抽吸。"""
    import librosa

    n = min(len(src), len(voc))
    src = src[:n].astype(np.float32)
    voc = voc[:n].astype(np.float32)
    fl, hop = 2048, 256
    es = 20 * np.log10(np.maximum(librosa.feature.rms(y=src, frame_length=fl, hop_length=hop)[0], 1e-9))
    ev = 20 * np.log10(np.maximum(librosa.feature.rms(y=voc, frame_length=fl, hop_length=hop)[0], 1e-9))
    m = min(len(es), len(ev))
    es, ev = es[:m], ev[:m]
    # 目标增益：让输出短时 RMS 跟踪原唱（提升上限 15 dB，避免把模型弱音过度放大）
    target_db = np.clip(es - ev, -45.0, 15.0)
    # 电平很低的片段视为静音/分离残留：输出压到 -60 dBFS。
    # 绝对阈值只在整体录音电平正常时启用（避免把本身就很安静的录音整段压掉），
    # 相对阈值留足 40 dB 余量（避免把“比高潮安静 30 dB 的轻声主歌”误当静音）。
    ref = float(np.percentile(es, 95))
    quiet = es < (ref - 40.0)
    if ref > -35.0:
        quiet |= es < -48.0
    target_db[quiet] = np.minimum(target_db[quiet], -60.0 - ev[quiet])
    # 平滑增益：衰减快（4ms），恢复稍慢（30ms），兼顾气口自然与短音节补齐
    g = 10.0 ** (target_db / 20.0)
    out_g = np.empty_like(g)
    a_att = float(np.exp(-hop / (0.004 * sr)))
    a_rel = float(np.exp(-hop / (0.030 * sr)))
    prev = float(g[0])
    for i in range(len(g)):
        gi = float(g[i])
        a = a_att if gi < prev else a_rel
        prev = a * prev + (1.0 - a) * gi
        out_g[i] = prev
    # librosa 的 center=True 帧中心就在 i*hop（前后已补 fl/2），不能再加 fl/2
    centers = np.arange(len(out_g)) * hop
    gain = np.interp(np.arange(n), centers, out_g).astype(np.float32)
    out = voc * gain
    sos = butter(2, 50, btype="highpass", fs=sr, output="sos")
    out = sosfilt(sos, out).astype(np.float32)
    peak = float(np.max(np.abs(out))) + 1e-9
    if peak > 0.98:
        out *= 0.98 / peak
    info = {"applied": True, "method": "envelope_follow",
            "ref_db": round(ref, 1),
            "min_gain_db": round(float(20 * np.log10(float(np.min(out_g)) + 1e-9)), 1)}
    return out, info


# ---------------------------------------------------------------- reverb

def make_ir(rt60: float, sr: int = SR, predelay: float = 0.02) -> np.ndarray:
    """Synthetic stereo impulse response: decaying noise + early reflections."""
    n = int(max(rt60 * 1.1, 0.3) * sr)
    rng = np.random.default_rng(20261227)
    t = np.arange(n) / sr
    decay = np.exp(-6.9078 * t / max(rt60, 1e-3))
    ir = np.zeros((n, 2), dtype=np.float32)
    for ch in range(2):
        noise = rng.standard_normal(n).astype(np.float32)
        noise = sosfilt(butter(2, 180, btype="highpass", fs=sr, output="sos"), noise)
        noise = sosfilt(butter(2, 7500, btype="lowpass", fs=sr, output="sos"), noise)
        tail = noise * decay
        for d, g in [(0.013, 0.38), (0.023, 0.28), (0.037, 0.2), (0.048, 0.14), (0.061, 0.1)]:
            k = int((d + 0.004 * ch) * sr)
            if k < n:
                tail[k] += g * (1 if ch == 0 else -1) * 0.5
        tail /= np.sqrt(np.sum(tail ** 2)) + 1e-9
        ir[:, ch] = tail
    pre = int(predelay * sr)
    if pre > 0:
        ir = np.vstack([np.zeros((pre, 2), dtype=np.float32), ir])
    return ir


def apply_reverb(voc: np.ndarray, preset: str, wet: float, sr: int = SR):
    """Convolve mono vocal with stereo IR, mix dry/wet, return stereo + tail."""
    p = REVERB_PRESETS.get(preset, REVERB_PRESETS["dry"])
    if preset == "dry" or wet <= 0.001:
        st = np.stack([voc, voc], axis=1).astype(np.float32)
        return st, {"preset": "dry", "wet": 0.0, "rt60": 0.0, "tail_s": 0.0}
    ir = make_ir(p["rt60"], sr, p["predelay"])
    out = np.zeros((len(voc) + ir.shape[0] - 1, 2), dtype=np.float32)
    for ch in range(2):
        out[:, ch] = fftconvolve(voc, ir[:, ch], mode="full")[: len(out)].astype(np.float32)
    dry = np.zeros_like(out)
    dry[: len(voc), 0] = voc
    dry[: len(voc), 1] = voc
    mix = (1.0 - wet) * dry + wet * out
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.86:
        mix *= 0.86 / peak
    return mix, {"preset": preset, "wet": float(wet), "rt60": p["rt60"],
                 "tail_s": float(ir.shape[0] / sr)}


def finalize_loudness(mix: np.ndarray, sr: int, dst_wav: Path, dst_mp3: Path,
                      model_label: str = "") -> dict:
    """Normalize to -14 LUFS, cap sample peak at -1.5 dBFS, export WAV + MP3."""
    import pyloudnorm as pyln
    from pydub import AudioSegment

    data = np.asarray(mix, dtype=np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    meter = pyln.Meter(sr)
    try:
        loud = float(meter.integrated_loudness(data))
        gain_db = -14.0 - loud if np.isfinite(loud) else 0.0
    except Exception:
        gain_db = 0.0
    out = data * (10 ** (gain_db / 20))
    peak = float(np.max(np.abs(out))) + 1e-9
    ceiling = 10 ** (-1.5 / 20)
    if peak > ceiling:
        out *= ceiling / peak
        peak = ceiling
    sf.write(str(dst_wav), out, sr, subtype="PCM_24")

    # 直接从内存 PCM 构造分段编码 MP3，避免 pydub 慢速重读 24-bit WAV（长音频可省近 10 秒）
    pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2")
    seg = AudioSegment(data=pcm.tobytes(), sample_width=2, frame_rate=sr, channels=2)
    artist = f"{model_label} · 粗制版大肥鱼声线翻唱工具" if model_label else "粗制版大肥鱼声线翻唱工具"
    seg.export(str(dst_mp3), format="mp3", bitrate="320k", tags={
        "title": "粗制版大肥鱼声线翻唱（AI）",
        "artist": artist,
        "album": "粗制版大肥鱼声线翻唱工具",
        "comment": "AI voice conversion; derivative work; non-commercial use only",
    })
    return {"gain_db": round(gain_db, 2), "peak_db": round(20 * np.log10(peak), 2)}


# ---------------------------------------------------------------- analysis

def _hnr_db(y: np.ndarray, sr: int) -> np.ndarray:
    fl, hop = 1024, 256
    if len(y) <= fl:
        return np.array([0.0])
    win = np.hanning(fl).astype(np.float32)
    lo, hi = int(sr / 1000), int(sr / 70)
    n_frames = 1 + (len(y) - fl) // hop
    offsets = np.arange(fl, dtype=np.int64)[None, :]
    out = []
    batch = max(1, 2_000_000 // fl)
    for b0 in range(0, n_frames, batch):
        starts = np.arange(b0, min(n_frames, b0 + batch), dtype=np.int64) * hop
        frames = y[starts[:, None] + offsets] * win[None, :]
        keep = np.sqrt(np.mean(frames ** 2, axis=1)) >= 1e-3
        if not np.any(keep):
            continue
        frames = frames[keep]
        frames = frames - frames.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(frames, n=2 * fl, axis=1)
        ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, n=2 * fl, axis=1)[:, :fl]
        ac = ac / (ac[:, :1] + 1e-9)
        seg = ac[:, lo:hi]
        if seg.shape[1] == 0:
            continue
        r = np.clip(np.max(seg, axis=1), 1e-4, 0.9999)
        out.append(10 * np.log10(r / (1 - r)))
    return np.concatenate(out) if out else np.array([0.0])


def _band_flatness(y: np.ndarray, sr: int, lo: int, hi: int) -> float:
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    seg = S[(f >= lo) & (f <= hi)]
    if seg.size == 0:
        return 0.0
    g = np.exp(np.mean(np.log(seg + 1e-10), axis=0))
    a = np.mean(seg, axis=0) + 1e-10
    return float(np.median(g / a))


def _rms_db(y: np.ndarray, fl: int = 1024, hop: int = 256) -> np.ndarray:
    import librosa
    r = librosa.feature.rms(y=y, frame_length=fl, hop_length=hop)[0]
    return 20 * np.log10(np.maximum(r, 1e-9))


def analyze_artifacts(src_wav: Path, voc_wav: Path, sr: int = 16000) -> dict:
    """Compare converted dry vocal against the source vocal for artifacts."""
    import librosa
    src, _ = librosa.load(str(src_wav), sr=sr, mono=True)
    voc, _ = librosa.load(str(voc_wav), sr=sr, mono=True)
    n = min(len(src), len(voc))
    src, voc = src[:n].astype(np.float32), voc[:n].astype(np.float32)

    raw, _ = sf.read(str(voc_wav), dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    peak_db = float(20 * np.log10(np.max(np.abs(raw)) + 1e-9))
    clip_samples = int(np.sum(np.abs(raw) >= 0.999))
    dc = float(np.mean(raw))

    rs, rv = _rms_db(src), _rms_db(voc)
    m = min(len(rs), len(rv))
    rs, rv = rs[:m], rv[:m]
    silence = rs < -50
    floor = float(np.median(rv[silence])) if silence.any() else float("nan")
    burst_frames = silence & (rv > -30)
    bursts = 0
    if burst_frames.any():
        idx = np.where(burst_frames)[0]
        bursts = 1 + int(np.sum(np.diff(idx) > 2))

    hs, hv = _hnr_db(src, sr), _hnr_db(voc, sr)
    hnr_src = float(np.median(hs))
    hnr_out = float(np.median(hv))
    hnr_p10 = float(np.percentile(hv, 10))

    flat_src = _band_flatness(src, sr, 4000, 8000)
    flat_out = _band_flatness(voc, sr, 4000, 8000)
    flat_ratio = flat_out / (flat_src + 1e-9)
    flat6_src = _band_flatness(src, sr, 6000, 12000)
    flat6_out = _band_flatness(voc, sr, 6000, 12000)
    flat6_ratio = flat6_out / (flat6_src + 1e-9)

    d = np.abs(np.diff(raw))
    jumps = int(np.sum(d > 0.4))

    items = [
        {"key": "clip", "label": "削波 / 过载", "value": f"{clip_samples} 个样本",
         "status": "ok" if clip_samples == 0 else "fail",
         "hint": "峰值超过满刻度的采样点数量"},
        {"key": "peak", "label": "换声干声峰值", "value": f"{peak_db:.1f} dBFS",
         "status": "ok" if peak_db <= -0.5 else "warn",
         "hint": "换声干声的数字峰值；最终成品会再统一母带到 -14 LUFS / 峰值 ≤ -1.5 dBFS"},
        {"key": "burst", "label": "气口 / 静音段杂点", "value": f"{bursts} 处",
         "status": "ok" if bursts == 0 else ("warn" if bursts <= 2 else "fail"),
         "hint": "原唱静音处被模型插入的短促噪声"},
        {"key": "flat", "label": "电音指标 · 高频平坦度", "value": f"{flat_ratio:.2f}×",
         "status": "ok" if flat_ratio <= 1.35 else ("warn" if flat_ratio <= 2.0 else "fail"),
         "hint": "4–8 kHz 噪声样能量相对原唱的比值；≤1.35 正常，>2.0 疑似电音/金属声"},
        {"key": "flat6", "label": "金属噪声 · 6–12 kHz", "value": f"{flat6_ratio:.2f}×",
         "status": "ok" if flat6_ratio <= 1.35 else ("warn" if flat6_ratio <= 2.0 else "fail"),
         "hint": "高频段（6–12 kHz）噪声样能量相对原唱的比值"},
        {"key": "hnr", "label": "谐噪比 HNR", "value": f"{hnr_out:.1f} dB",
         "status": "ok" if hnr_out >= 9.5 else ("warn" if hnr_out >= 7 else "fail"),
         "hint": f"原唱 {hnr_src:.1f} dB；低于 9 dB 提示气声/噪声偏多（p10 {hnr_p10:.1f} dB）"},
        {"key": "floor", "label": "静音底噪", "value": (f"{floor:.1f} dBFS" if not np.isnan(floor) else "—"),
         "status": "ok" if (np.isnan(floor) or floor <= -55) else ("warn" if floor <= -45 else "fail"),
         "hint": "原唱静音段中模型的残留噪声电平"},
        {"key": "dc", "label": "直流偏移", "value": f"{dc:+.5f}",
         "status": "ok" if abs(dc) < 0.01 else "warn", "hint": "波形中心偏移，应接近 0"},
    ]

    score = 100.0
    score -= min(clip_samples, 1) * 25
    score -= bursts * 6
    if flat_ratio > 1.35:
        score -= min((flat_ratio - 1.35) * 30, 18)
    if flat6_ratio > 1.35:
        score -= min((flat6_ratio - 1.35) * 30, 18)
    if hnr_out < 9.5:
        score -= min((9.5 - hnr_out) * 5, 20)
    if not np.isnan(floor) and floor > -55:
        score -= min((floor + 55) * 1.2, 15)
    if abs(dc) >= 0.01:
        score -= 5
    score = int(round(max(0.0, min(100.0, score))))

    if score >= 90:
        verdict, summary = "pass", "未发现明显电音或杂音，可放心使用"
    elif score >= 75:
        verdict, summary = "warn", "有轻微瑕疵，建议试听后决定"
    else:
        verdict, summary = "fail", "检测到明显杂音，建议调整参数后重试"

    return {
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "items": items,
        "metrics": {
            "peak_db": round(peak_db, 2),
            "clip_samples": clip_samples,
            "bursts": bursts,
            "flat_ratio": round(flat_ratio, 3),
            "flat6_ratio": round(flat6_ratio, 3),
            "hnr_db": round(hnr_out, 2),
            "hnr_src_db": round(hnr_src, 2),
            "hnr_p10_db": round(hnr_p10, 2),
            "floor_db": None if np.isnan(floor) else round(floor, 1),
            "dc": round(dc, 5),
            "jumps": jumps,
        },
    }


def make_spectrogram(src_wav: Path, voc_wav: Path, png_path: Path, label: str = "换声输出") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa
    sr = 22050
    hop = 2048  # 显示用时间分辨率：比 512 少 4 倍网格，长音频绘图快数倍且 110dpi 下无可见损失
    src, _ = librosa.load(str(src_wav), sr=sr, mono=True)
    voc, _ = librosa.load(str(voc_wav), sr=sr, mono=True)
    n = min(len(src), len(voc))
    src, voc = src[:n], voc[:n]
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True, facecolor="#0d1216")
    for ax, y, title, color in [
        (axes[0], src, "REFERENCE / 原唱干声", "#7f9aa8"),
        (axes[1], voc, f"CONVERTED / {label}", "#f2a65a"),
    ]:
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)), ref=np.max)
        librosa.display.specshow(D, sr=sr, hop_length=hop, x_axis="time", y_axis="log",
                                 ax=ax, cmap="magma")
        ax.set_title(title, color=color, fontsize=10, loc="left", pad=8, family="monospace")
        ax.set_ylim(40, 12000)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(colors="#6f8590", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1f2a31")
    fig.tight_layout(pad=0.8)
    fig.savefig(png_path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------- job runner

def new_job_dir(job_id: str) -> Path:
    d = OUTPUT_ROOT / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_pipeline(job_id: str, input_path: Path, options: dict, progress):
    """Run all stages for one job and return the public result dict."""
    t_start = time.time()
    jd = new_job_dir(job_id)
    preset = options.get("preset", "plate")
    if preset not in REVERB_PRESETS:
        preset = "plate"
    wet = float(options.get("wet", REVERB_PRESETS[preset]["wet"]))
    wet = max(0.0, min(1.0, wet))
    pitch = int(options.get("pitch", 0))
    pitch = max(-12, min(12, pitch))
    model_id = options.get("model_id", DEFAULT_MODEL)
    if model_id not in MODELS:
        model_id = DEFAULT_MODEL
    model = MODELS[model_id]
    index_rate = float(options.get("index_rate", model["index_rate"]))
    protect = float(options.get("protect", model["protect"]))
    cleanup = bool(options.get("cleanup", True))
    keep_bgm = bool(options.get("keep_bgm", True))

    progress("decode", "解码参考音…", 5)
    stereo = decode_stereo(input_path, SR)
    duration = len(stereo) / SR
    if duration < 1.0:
        raise ValueError("音频过短（至少 1 秒）")
    if duration > MAX_SECONDS:
        raise ValueError(f"音频过长（上限 {MAX_SECONDS // 60} 分钟）")

    input_wav = jd / "input.wav"
    bgm = None
    sep_info: dict = {"enabled": keep_bgm, "applied": False}
    if keep_bgm:
        progress("separate", "分离人声与伴奏…", 8)
        try:
            vocals, inst = separate_vocal(
                stereo, SR,
                on_progress=lambda frac: progress("separate", "分离人声与伴奏…", 8 + int(12 * frac)),
            )
            vocal_db = _level_db(vocals)
            inst_db = _level_db(inst)
            # 用“有效段落”电平判断是否真有伴奏：避免把干声分离残留的低声压室噪误当伴奏
            vocal_act = _active_rms_db(vocals)
            inst_act = _active_rms_db(inst)
            has_bgm = inst_act > -55.0 and inst_act > vocal_act - 25.0
            sep_info.update(vocal_db=round(vocal_db, 1), instrumental_db=round(inst_db, 1),
                            vocal_active_db=round(vocal_act, 1),
                            instrumental_active_db=round(inst_act, 1),
                            has_bgm=bool(has_bgm))
            if has_bgm:
                sf.write(str(jd / "vocals.wav"), vocals, SR, subtype="PCM_24")
                sf.write(str(jd / "no_vocals.wav"), inst, SR, subtype="PCM_24")
                bgm = inst
                source_mono = vocals.mean(axis=1).astype(np.float32)
                sep_info["applied"] = True
            else:
                sep_info["reason"] = "未检测到伴奏（按干声处理）"
        except Exception as exc:
            sep_info["error"] = str(exc)[:200]
    if bgm is None:
        source_mono = stereo.mean(axis=1).astype(np.float32)
    sf.write(str(input_wav), source_mono, SR, subtype="PCM_24")

    progress("convert", f"音色转换中（{model['label']}）…", 20)
    converted_raw = jd / "converted_raw.wav"
    convert_vocal(input_wav, converted_raw, pitch=pitch, index_rate=index_rate,
                  protect=protect, model_id=model_id)

    progress("clean", "对齐时间轴并清理气口…", 68)
    src = load_wav(input_wav, SR)
    voc = load_wav(converted_raw, SR)
    n = min(len(src), len(voc))
    src, voc = src[:n], voc[:n]
    voc, align_info = warp_to_source(src, voc, SR)
    clean_info = None
    if cleanup:
        voc, clean_info = follow_source_envelope(src, voc, SR)
    clean_wav = jd / "converted_clean.wav"
    sf.write(str(clean_wav), voc, SR, subtype="PCM_24")

    progress("reverb", "添加混响与母带处理…", 80)
    reverbed, rev_info = apply_reverb(voc, preset, wet, SR)
    mix_info = None
    if bgm is not None:
        final_mix, mix_info = mix_with_bgm(reverbed, bgm, SR)
    else:
        final_mix = reverbed
    final_wav = jd / "final.wav"
    final_mp3 = jd / "final.mp3"
    loud_info = finalize_loudness(final_mix, SR, final_wav, final_mp3, model_label=model["short"])

    progress("analyze", "检测电音与杂音…", 92)
    report = analyze_artifacts(input_wav, clean_wav)
    spectro = jd / "spectrogram.png"
    try:
        make_spectrogram(input_wav, clean_wav, spectro, label=model["short"])
    except Exception:
        pass

    base = f"/outputs/{job_id}"
    audio = {
        "final_wav": f"{base}/final.wav",
        "final_mp3": f"{base}/final.mp3",
        "dry_wav": f"{base}/converted_clean.wav",
        "spectrogram": f"{base}/spectrogram.png?t={int(time.time())}",
    }
    if bgm is not None:
        audio["vocals"] = f"{base}/vocals.wav"
        audio["instrumental"] = f"{base}/no_vocals.wav"
    result = {
        "job_id": job_id,
        "duration": round(len(final_mix) / SR, 2),
        "audio": audio,
        "report": report,
        "options": {"preset": preset, "wet": wet, "pitch": pitch,
                    "index_rate": index_rate, "protect": protect, "cleanup": cleanup,
                    "keep_bgm": keep_bgm, "model_id": model_id,
                    "model_label": model["short"]},
        "separation": sep_info,
        "cleanup": clean_info,
        "mix": mix_info,
        "alignment": align_info,
        "reverb": rev_info,
        "loudness": loud_info,
        "elapsed": round(time.time() - t_start, 1),
    }
    (jd / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
