# NOTICE · 第三方素材与许可

本仓库是“粗制版大肥鱼声线翻唱工具”的代码部分，**不是原创工具**，而是对现有开源推理工具与第三方声线模型的整合 / 改造。本仓库不包含任何声线模型权重、训练数据或歌曲素材；运行时从本地路径加载。

## 声线模型

### 大肥鱼 RVC 演唱版 v1

- 作者 / 音色整理：YinZilu / 尹紫鹭幻想社
- 权重与匹配索引：CC BY-NC 4.0（署名、非商业）
- 发布与数据来源：[ModelScope · YinZilu/da-fei-yu-girl-voice-zh](https://modelscope.cn/datasets/YinZilu/da-fei-yu-girl-voice-zh)
- 建议署名文本：“大肥鱼 RVC v1，YinZilu / 尹紫鹭幻想社，CC BY-NC 4.0；修改：接入本工具的分离、换声、混音与后处理流程。”
- 本仓库未修改模型权重，也未随仓库分发权重。

### 飞鱼声线 FeiyuVoice-RVC v1

- 来源：网络公开的 RVC 声线模型（本地文件），检查点元数据未署名，原始发布渠道不详。
- 如你是作者或知情者，欢迎联系补充署名与原始链接。

## 推理引擎与依赖（均不随本仓库分发）

| 名称 | 许可 | 用途 |
|---|---|---|
| [Applio](https://github.com/IAHispano/Applio) | MIT | RVC 推理后端（运行时接入） |
| [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | MIT | RVC 架构与预训练 |
| [Demucs](https://github.com/facebookresearch/demucs) | MIT | 人声 / 伴奏分离 |
| [ContentVec](https://github.com/auspicious3000/contentvec) | MIT | 内容特征 |
| [RMVPE](https://github.com/yxlllc/RMVPE) | MIT | 音高提取 |
| PyTorch / torchaudio | BSD-style | XPU 推理运行时 |
| ffmpeg | LGPL/GPL（依构建） | 音频解码 / 编码 |

“大肥鱼”“飞鱼”等名称与角色形象归各自权利人所有；本项目与 DeepSeek 等官方无关联，也未获得任何官方背书。生成音频仅供个人学习、娱乐与非商业用途。
