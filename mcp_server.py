"""
MCP 服务 — opencode 通过 MCP 协议调用工具
"""

import sys
from model_manager import load_tts, load_asr, load_aligner
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("mcp-tools")


@mcp.tool()
def tts_design(text: str, instruct: str = "温暖柔和的年轻女性声音") -> str:
    """语音设计：根据文本和声音描述生成语音，返回 WAV 文件路径"""
    fn = load_tts("design")
    return fn(text, instruct, language="zh")


@mcp.tool()
def tts_clone(text: str, ref_audio: str, ref_text: str) -> str:
    """声音克隆：根据文本和参考音频生成克隆语音，返回 WAV 文件路径"""
    fn = load_tts("clone")
    return fn(text, ref_audio, ref_text, language="zh")


@mcp.tool()
def tts_custom(text: str, voice: str = "Serena", instruct: str = None) -> str:
    """定制音色：使用预置音色生成语音，返回 WAV 文件路径
    可用音色: Serena, Vivian, Uncle_Fu, Ryan, Aiden, Ono_Anna, Sohee, Eric, Dylan
    """
    fn = load_tts("custom")
    return fn(text, voice=voice, instruct=instruct, language="zh")


@mcp.tool()
def asr(audio_path: str) -> str:
    """语音转文字：识别音频文件中的语音内容，返回文字"""
    fn = load_asr()
    text, lang = fn(audio_path, language="zh", quiet=True)
    return text


@mcp.tool()
def subtitle(audio_path: str, text: str) -> str:
    """字幕生成：根据语音和文本生成对齐字幕（SRT 格式），返回字幕文件路径"""
    fn = load_aligner()
    return fn(audio_path, text)


def main():
    print("MCP Tools 服务已启动（stdio 模式）", file=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
