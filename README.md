# 粗制版大肥鱼声线翻唱工具

本地运行的歌声换声 Web 工具：上传干声或整首歌 → 自动分离人声 / 伴奏（Demucs）→ 选择声线做 RVC 换声 → 混回原伴奏 → 卷积混响 → 电音 / 杂音检测 → 试听与下载。

> **本项目并非原创**，是对现有开源推理工具与第三方声线模型的粗制整合 / 改造版本（“粗制版”即此意）。原始算法、模型与训练数据来自下文“素材来源”所列项目与作者；本仓库只做流程编排、Intel 核显推理适配、分块拼接修复与后处理整合。

## 功能

- **上传**：WAV / MP3 / FLAC / M4A 等（≤ 5 分钟、≤ 60 MB），页面显示波形与时长。
- **双声线切换**：飞鱼声线 FeiyuVoice-RVC v1（40 kHz）与大肥鱼 RVC 演唱版 v1（48 kHz）可在页面切换，自动套用各自的推荐 index / protect 参数。
- **保留原伴奏**：用 Demucs htdemucs 分离人声与伴奏，只对干声换声、加混响，再把原始伴奏按比例混回（背景音乐不被换声影响）；纯干声输入自动跳过混音。
- **无缝分块**：长音频按静音点分块推理，块间做 20 ms 交叉淡化并补齐 HuBERT 丢帧，修复长歌接缝处的“突然电音 / 断掉一帧”问题。
- **包络跟随清理**：换声输出短时响度跟随原唱干声包络，静音段模型幻觉噪声压回原电平，气口不被硬门限切断。
- **混响**：干声 / 小房间 / 板式 / 大厅 / 教堂 5 种预设 + 湿声比例；合成脉冲响应做卷积混响。
- **母带**：统一到 -14 LUFS、峰值 ≤ -1.5 dBFS，导出 WAV + 320 kbps MP3。
- **检测报告（8 项）**：削波、峰值、气口杂点、4–8 kHz 高频平坦度、6–12 kHz 金属噪声、HNR、静音底噪、直流偏移；给出 0–100 评分与结论。

## 启动

双击 `start.bat`：脚本会先 `conda activate intel`，再用 Intel Arc 核显（XPU）推理。浏览器自动打开 <http://127.0.0.1:8765>。

> 必须激活 `intel` 环境后启动：base 环境 `Library\bin` 里的旧 `sycl8.dll` 会与 XPU 版 PyTorch 冲突（WinError 127）。

## 目录

```
voice-lab/
├─ server.py         FastAPI 接口 + 静态站点 + 任务队列
├─ pipeline.py       解码 / 分离 / 换声 / 对齐 / 清理 / 混响 / 母带 / 检测
├─ static/           index.html / styles.css / app.js
├─ outputs/<job_id>/ 每次任务的中间文件与成品（含 vocals.wav、no_vocals.wav、final.wav/mp3）
├─ start.bat         一键启动
└─ README.md
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 引擎是否就绪 |
| GET | `/api/presets` | 混响预设与限制 |
| GET | `/api/models` | 可切换声线模型列表 |
| POST | `/api/jobs` | multipart：`file`、`preset`、`wet`、`cleanup`、`keep_bgm`、`model`、`pitch`、`index_rate`、`protect` → `{job_id}` |
| GET | `/api/jobs/{job_id}` | 任务状态、进度与结果 |

## 本地依赖与路径

- Python 环境：`D:\Anaconda\envs\intel`（torch 2.8.0+xpu、torchaudio、demucs、Applio 后端、fastapi、uvicorn、pydub、pyloudnorm、librosa、matplotlib 等）
- 推理引擎：`D:\AI唱歌\tools\Applio`
- 声线模型：
  - `D:\AI唱歌\models\feiyuvoice-rvc\FeiyuVoice-RVC-v1.pth` + `FeiyuVoice-RVC-v1.index`
  - `D:\AI唱歌\models\dafeiyu-singing-rvc-v1\dafeiyu-singing-rvc-v1.pth` + `.index`
- Demucs htdemucs 权重在 HuggingFace 本地缓存；系统 PATH 需有 `ffmpeg`

## 素材来源与许可

### 声线模型

| 模型 | 作者 / 来源 | 许可 |
|---|---|---|
| 大肥鱼 RVC 演唱版 v1（`dafeiyu-singing-rvc-v1`，48 kHz，300 轮） | YinZilu / 尹紫鹭幻想社；数据集与发布信息见 [ModelScope · da-fei-yu-girl-voice-zh](https://modelscope.cn/datasets/YinZilu/da-fei-yu-girl-voice-zh) | CC BY-NC 4.0（署名、非商业） |
| 飞鱼声线 FeiyuVoice-RVC v1（40 kHz） | 网络公开 RVC 声线模型（本地文件，检查点元数据未署名，原始发布渠道不详） | 随原发布者；如知情请补充署名与链接 |

本项目不修改模型权重，只接入推理并做后处理。若你是模型作者或知情者，欢迎补充正确署名与原始链接。

### 引擎与依赖

- [Applio](https://github.com/IAHispano/Applio)（MIT）—— RVC 推理后端（本仓库通过运行时补丁接入 XPU、无缝分块与后处理，未内置其源码）
- [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) —— RVC 架构与预训练
- [Demucs](https://github.com/facebookresearch/demucs)（MIT）—— 人声 / 伴奏分离
- [ContentVec](https://github.com/auspicious3000/contentvec) —— 内容特征
- [RMVPE](https://github.com/yxlllc/RMVPE) —— 音高提取
- 以及 PyTorch、ffmpeg 等

“大肥鱼”“飞鱼”等名称与角色形象归各自权利人所有；本项目与 DeepSeek 等官方无关联，也未获得任何官方背书。

## 使用限制

- Intel 核显推理：短音频热态约 2–6 秒；5 分钟带伴奏歌曲约 2.5–3 分钟（含 Demucs 分离）。
- 生成音频仅供个人学习、娱乐与非商业用途；公开发布请标注 AI 生成内容并遵守平台规则。
- 参考音越干净转换越自然；带伴奏的歌曲会自动分离人声并保留原伴奏。
