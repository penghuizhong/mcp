"""
统一交互终端 — 菜单 + 快捷子命令
"""

import sys
import argparse
from pathlib import Path

MCP_DIR = Path(__file__).parent


def _import_module(rel_path: str):
    import importlib.util
    path = MCP_DIR / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_chat():
    _import_module("mlx-lm/chat.py").interactive_loop


def cmd_design():
    _import_module("mlx-audio/voicedesign.py").interactive_mode()


def cmd_clone():
    _import_module("mlx-audio/clone.py").interactive_mode()


def cmd_custom():
    _import_module("mlx-audio/custom.py").interactive_mode()


def cmd_asr():
    _import_module("mlx-audio/asr.py").interactive_mode()


def cmd_sub():
    _import_module("mlx-audio/subtitle.py").interactive()


MENU = """
╔════════════════════════════╗
║  MCP Tools                  ║
╠════════════════════════════╣
║  1) 💬 对话                  ║
║  2) 🔊 语音设计               ║
║  3) 🎤 声音克隆               ║
║  4) 🗣️ 定制音色               ║
║  5) 📝 语音转文字             ║
║  6) 📺 字幕生成               ║
║  0) 退出                     ║
╚════════════════════════════╝
"""

CMDS = {
    "1": ("💬 对话", cmd_chat),
    "2": ("🔊 语音设计", cmd_design),
    "3": ("🎤 声音克隆", cmd_clone),
    "4": ("🗣️ 定制音色", cmd_custom),
    "5": ("📝 语音转文字", cmd_asr),
    "6": ("📺 字幕生成", cmd_sub),
}


def interactive_menu():
    print(MENU)
    while True:
        try:
            choice = input("请选择 (0-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出")
            sys.exit(0)

        if choice == "0":
            print("退出")
            sys.exit(0)

        if choice in CMDS:
            name, fn = CMDS[choice]
            print(f"\n── {name} ──\n")
            try:
                fn()
            except KeyboardInterrupt:
                print()
            print(MENU)
        else:
            print("无效选择，请输入 0-6\n")


def main():
    parser = argparse.ArgumentParser(description="MCP Tools 交互终端")
    parser.add_argument("cmd", nargs="*", help="子命令: chat / tts design / tts clone / tts custom / asr / sub")
    args = parser.parse_args()

    if not args.cmd:
        interactive_menu()
        return

    joined = " ".join(args.cmd)

    if joined in ("chat", "c"):
        cmd_chat()()
    elif joined in ("tts design", "design", "d"):
        cmd_design()()
    elif joined in ("tts clone", "clone", "cl"):
        cmd_clone()()
    elif joined in ("tts custom", "custom", "cu"):
        cmd_custom()()
    elif joined == "asr" or joined == "a":
        cmd_asr()()
    elif joined in ("sub", "subtitle", "s"):
        cmd_sub()()
    else:
        print(f"未知子命令: {joined}")
        print("可用: chat, design, clone, custom, asr, sub")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
