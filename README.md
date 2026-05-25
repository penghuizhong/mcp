# MCP Tools

本地 MLX 音频/语音工具集。

## 入口

| 文件               | 用途                                  |
| ------------------ | ------------------------------------- |
| `terminal.py`      | 统一交互终端（你日常用）              |
| `mcp_server.py`    | MCP 服务（opencode 后台调用）         |
| `webui.py`         | Web 界面（偶尔可视化/演示）           |
| `model_manager.py` | 共享模型管理（三个入口共用）          |

## 语音合成

| 文件             | 模型                                 | 功能                                 |
| ---------------- | ------------------------------------ | ------------------------------------ |
| `mlx-audio/voicedesign.py` | Qwen3-TTS-VoiceDesign-8bit | 语音设计：文本 + 声音描述 → 语音     |
| `mlx-audio/clone.py`       | Qwen3-TTS-Base-8bit        | 声音克隆：文本 + 参考音频 → 克隆语音 |
| `mlx-audio/custom.py`      | Qwen3-TTS-CustomVoice-8bit | 定制音色：文本 + 预置音色 → 语音     |

## 语音识别

| 文件                    | 模型                          | 功能                              |
| ----------------------- | ----------------------------- | --------------------------------- |
| `mlx-audio/asr.py`      | Qwen3-ASR-0.6B-8bit           | 语音转文字                        |
| `mlx-audio/subtitle.py` | Qwen3-ForcedAligner-0.6B-8bit | 语音 + 文本 → 对齐字幕（SRT/VTT） |

## 聊天

| 文件               | 模型                  | 功能                    |
| ------------------ | --------------------- | ----------------------- |
| `mlx-lm/chat.py`   | Qwen3.5-4B-OptiQ-4bit | 本地聊天 + 流式语音朗读 |

## 使用方式

### 交互终端（推荐）

```bash
# 菜单模式
uv run python terminal.py

# 或跳过菜单直接进入功能
uv run python terminal.py chat       # 对话
uv run python terminal.py design     # 语音设计
uv run python terminal.py clone      # 声音克隆
uv run python terminal.py custom     # 定制音色
uv run python terminal.py asr        # 语音转文字
uv run python terminal.py sub        # 字幕生成
```

### MCP 服务

常驻后台，供 opencode 通过 MCP 协议调用。

```bash
uv run python mcp_server.py
```

opencode 配置（`opencode.jsonc`）已内置 `mcp_tools` 条目，自动启动。

可用工具：`tts_design`、`tts_clone`、`tts_custom`、`asr`、`subtitle`。

### Web 界面

```bash
uv run python webui.py
# → http://localhost:7860
```

### 直接使用各模块

```bash
uv run python mlx-audio/clone.py --text "你好" --ref-audio ref.wav --ref-text "参考文本"
uv run python mlx-audio/voicedesign.py          # 交互模式
```

## 模型管理策略

| 模型             | 加载时机         | 卸载时机                     |
| ---------------- | ---------------- | ---------------------------- |
| TTS（设计/克隆/定制） | 第一次调用时     | 切换到另一个 TTS 类型时卸载 |
| ASR              | 第一次调用时     | 不卸载（常驻）               |
| 字幕对齐         | 第一次调用时     | 不卸载（常驻）               |

## 其他 MCP 服务

| 目录               | 功能                                           |
| ------------------ | ---------------------------------------------- |
| `fun-asr/`         | 语音识别 MCP 服务                              |
| `qwen3-asr/`       | Qwen3-ASR MCP 服务                             |
| `local_fast_grep/` | 本地代码搜索 MCP 服务（基于 ripgrep）          |

## 依赖

- `mlx-audio` / `mlx-lm`（MLX 音频/语言模型）
- `sounddevice`（本地播放）
- `librosa`（音频重采样）
- `gradio`（Web 界面）
- `mcp`（MCP 协议服务端）
