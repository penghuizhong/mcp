# MCP Tools

本地 MLX 音频/语音工具集。

## 语音合成

| 文件             | 模型                                 | 功能                                 |
| ---------------- | ------------------------------------ | ------------------------------------ |
| `voicedesign.py` | Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit | 语音设计：文本 + 声音描述 → 语音     |
| `clone.py`       | Qwen3-TTS-12Hz-1.7B-Base-8bit        | 声音克隆：文本 + 参考音频 → 克隆语音 |
| `custom.py`      | Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit | 定制音色：文本 + 预置音色 → 语音     |

## 语音识别

| 文件          | 模型                          | 功能                              |
| ------------- | ----------------------------- | --------------------------------- |
| `asr.py`      | Qwen3-ASR-0.6B-8bit           | 语音转文字                        |
| `subtitle.py` | Qwen3-ForcedAligner-0.6B-8bit | 语音 + 文本 → 对齐字幕（SRT/VTT） |

## 使用方法

所有工具均支持两种模式：

**命令行模式**：直接传参
```bash
python clone.py --text "你好" --ref-audio ref.wav --ref-text "参考文本"
```

**交互模式**：不传参自动进入
```bash
python voicedesign.py
```

## 聊天

| 文件             | 模型                  | 功能                    |
| ---------------- | --------------------- | ----------------------- |
| `mlx-lm/chat.py` | Qwen3.5-4B-OptiQ-4bit | 本地聊天 + 流式语音朗读 |

## MCP 服务

| 目录               | 功能                                           |
| ------------------ | ---------------------------------------------- |
| `fun-asr/`         | 语音识别 MCP 服务（server），提供 ASR 工具调用 |
| `qwen3-asr/`       | Qwen3-ASR MCP 服务（server），ASR 工具封装     |
| `local_fast_grep/` | 本地代码搜索 MCP 服务（server），基于 ripgrep  |

## 依赖

- `mlx-audio` / `mlx-lm`（MLX 音频/语言模型）
- `sounddevice`（本地播放）
- `librosa`（音频重采样）
- `mcp`（MCP 协议服务端）
