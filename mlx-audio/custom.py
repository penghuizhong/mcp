import sys
import argparse
import json
from pathlib import Path

from mlx_audio.tts.utils import load_model

MODEL_PATH = "/Users/mac/.cache/huggingface/hub/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit "
DEFAULT_OUTPUT_PATH = "./outputs/voice/"
DEFAULT_VOICE = "Serena"
DEFAULT_SPEED = 1.0
DEFAULT_INSTRUCT = "专业严谨的学姐风"
DEFAULT_SAVE_WAV = True
DEFAULT_PLAY = False

SPEAKERS = {
    "Serena": {"name": "塞蕾娜", "gender": "女声", "desc": "温暖、温柔的年轻女性声音", "lang": "中文"},
    "Vivian": {"name": "薇薇安", "gender": "女声", "desc": "明亮、略带棱角感的年轻女性声音", "lang": "中文"},
    "Uncle_Fu": {"name": "傅叔叔", "gender": "男声", "desc": "成熟男性声音，音色低沉柔和", "lang": "中文"},
    "Ryan": {"name": "瑞安", "gender": "男声", "desc": "富有节奏感的动态男声", "lang": "英文"},
    "Aiden": {"name": "艾登", "gender": "男声", "desc": "阳光美国男性声音，中频清晰", "lang": "英文"},
    "Ono_Anna": {"name": "小野安娜", "gender": "女声", "desc": "活泼的日语女性声音，轻快灵活", "lang": "日文"},
    "Sohee": {"name": "Sohee", "gender": "女声", "desc": "温暖感人的韩语女性声音", "lang": "韩文"},
    "Eric": {"name": "Eric", "gender": "男声", "desc": "活泼成都男性声音，略带沙哑的明亮感", "lang": "中文(四川方言)"},
    "Dylan": {"name": "迪伦", "gender": "男声", "desc": "年轻北京男性声音，清晰自然", "lang": "中文(北京方言)"},
}

LANG_MAP = {
    "auto": "auto",
    "zh": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
}

_model = None


def get_model():
    global _model
    if _model is None:
        print("正在加载 Qwen3-TTS-CustomVoice 模型...", file=sys.stderr)
        _model = load_model(MODEL_PATH)
        print("模型加载完成", file=sys.stderr)
    return _model


def _save_wav(path, audio, sr):
    import numpy as np
    from mlx_audio.audio_io import write as audio_write
    audio_write(path, np.array(audio), sr, format="wav")


def tts(text: str, voice: str = "Serena", speed: float = 1.0, output: str = None, instruct: str = None, language: str = "auto"):
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")
    speaker = voice.capitalize() if "_" not in voice else "_".join(w.capitalize() for w in voice.split("_"))

    results = list(model.generate(
        text=text,
        voice=speaker,
        lang_code=lang,
        instruct=instruct,
        speed=speed,
        verbose=False,
    ))
    audio = results[0].audio
    sr = results[0].sample_rate

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _save_wav(str(output_path), audio, sr)
        return str(output_path)
    else:
        output_dir = Path(DEFAULT_OUTPUT_PATH)
        output_dir.mkdir(parents=True, exist_ok=True)
        name = text[:20].replace(" ", "_")
        path = output_dir / f"{name}_{speaker}.wav"
        _save_wav(str(path), audio, sr)
        return str(path)


def play(text: str, voice: str = "Serena", speed: float = 1.0, instruct: str = None, language: str = "auto"):
    import sounddevice as sd
    import numpy as np
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")
    speaker = voice.capitalize() if "_" not in voice else "_".join(w.capitalize() for w in voice.split("_"))

    results = list(model.generate(
        text=text,
        voice=speaker,
        lang_code=lang,
        instruct=instruct,
        speed=speed,
        verbose=False,
    ))
    audio = np.array(results[0].audio, dtype=np.float32)
    sr = results[0].sample_rate
    sd.play(audio, sr)
    sd.wait()


def list_voices():
    lines = []
    for vid, info in SPEAKERS.items():
        lines.append(f"  {vid:12s} [{info['gender']}] {info['desc']} (母语: {info['lang']})")
    return "\n".join(lines)


def interactive_mode():
    import sounddevice as sd
    import numpy as np

    print("\nQwen3-TTS CustomVoice 语音合成工具")
    print(f"默认输出路径: {Path(DEFAULT_OUTPUT_PATH).absolute()}")
    print()
    print("可用音色:")
    print(list_voices())
    print()
    print("命令说明:")
    print("  输入文字后按回车生成语音")
    print("  /v <音色>    - 设置音色（默认：Serena）")
    print("  /s <速度>    - 设置语速（默认：1.0）")
    print("  /i <指令>    - 设置语气指令")
    print("  /l <语言>    - 设置语言（auto/zh/en/ja/ko等）")
    print("  /savewav     - 切换保存WAV模式（开/关）")
    print("  /play        - 切换播放模式（开/关）")
    print("  /o <路径>    - 设置输出文件路径")
    print("  /help        - 显示此帮助")
    print("  /quit 或 /q  - 退出")
    print()

    current_voice = DEFAULT_VOICE
    current_speed = DEFAULT_SPEED
    current_instruct = DEFAULT_INSTRUCT
    current_language = "auto"
    current_output = None
    do_save = DEFAULT_SAVE_WAV
    do_play = DEFAULT_PLAY

    print(f"当前设置: 音色={current_voice} | 语速={current_speed} | 语言={current_language} | 保存WAV={'开' if do_save else '关'} | 播放={'开' if do_play else '关'}")
    print()

    while True:
        try:
            raw = input("请输入文本或文本路径；").strip().strip("'").strip('"')
            if not raw:
                continue

            text_path = Path(raw)
            if text_path.exists() and text_path.is_file():
                text = text_path.read_text(encoding="utf-8").strip()
                print("正在生成语音...", file=sys.stderr)
                if do_play:
                    play(text, current_voice, speed=current_speed, instruct=current_instruct, language=current_language)
                    print("播放完成")
                if do_save:
                    path = tts(text, current_voice, speed=current_speed, instruct=current_instruct, language=current_language, output=current_output)
                    print(f"已保存: {path}")
                print()
                continue

            if raw.startswith("/"):
                parts = raw.split(None, 1)
                cmd = parts[0].lower()

                if cmd in ("/quit", "/q"):
                    print("退出交互模式")
                    break
                elif cmd == "/help":
                    print("\n命令说明:")
                    print("  /v <音色>    - 设置音色")
                    print("  /s <速度>    - 设置语速")
                    print("  /i <指令>    - 设置语气指令")
                    print("  /l <语言>    - 设置语言")
                    print("  /savewav     - 切换保存WAV模式")
                    print("  /play        - 切换播放模式")
                    print("  /o <路径>    - 设置输出文件路径")
                    print("  /help        - 显示帮助")
                    print("  /quit        - 退出\n")
                elif cmd == "/v" and len(parts) > 1:
                    v = parts[1]
                    if v in SPEAKERS:
                        current_voice = v
                        print(f"音色已设置为: {v}\n")
                    else:
                        print(f"未知音色: {v}，使用 /list 查看可用音色\n")
                elif cmd == "/s" and len(parts) > 1:
                    try:
                        current_speed = float(parts[1])
                        print(f"语速已设置为: {current_speed}\n")
                    except ValueError:
                        print("语速必须为数字\n")
                elif cmd == "/i" and len(parts) > 1:
                    current_instruct = parts[1]
                    print(f"语气指令已设置为: {current_instruct}\n")
                elif cmd == "/l" and len(parts) > 1:
                    lang = parts[1]
                    if lang in LANG_MAP:
                        current_language = lang
                        print(f"语言已设置为: {current_language}\n")
                    else:
                        print(f"不支持的语言: {lang}，使用 /help 查看可用语言\n")
                elif cmd == "/savewav":
                    do_save = not do_save
                    print(f"保存WAV模式: {'开启' if do_save else '关闭'}\n")
                elif cmd == "/play":
                    do_play = not do_play
                    print(f"播放模式: {'开启' if do_play else '关闭'}\n")
                elif cmd == "/o" and len(parts) > 1:
                    current_output = parts[1]
                    print(f"输出文件已设置为: {current_output}\n")
                else:
                    print("未知命令，输入 /help 查看帮助\n")
                continue

            text = raw
            print("正在生成语音...", file=sys.stderr)

            if do_play:
                play(text, current_voice, speed=current_speed, instruct=current_instruct, language=current_language)
                print("播放完成")
            if do_save:
                path = tts(text, current_voice, speed=current_speed, instruct=current_instruct, language=current_language, output=current_output)
                print(f"已保存: {path}")
            print()

        except KeyboardInterrupt:
            print("\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS CustomVoice 语音合成工具")
    parser.add_argument("--text", help="要合成的文字内容（或文本文件路径）")
    parser.add_argument("--voice", "-v", default=DEFAULT_VOICE, help="音色（默认：Serena）")
    parser.add_argument("--speed", "-s", type=float, default=DEFAULT_SPEED, help="语速（默认：1.0）")
    parser.add_argument("--instruct", "-i", default=DEFAULT_INSTRUCT, help="语气指令")
    parser.add_argument("--lang", "--language", default="auto", help="语言（auto/zh/en/ja/ko等）")
    parser.add_argument("--output", "-o", help="输出文件路径（默认保存到 ./outputs/voice/）")
    parser.add_argument("--play", action="store_true", help="直接播放声音而不保存文件")
    parser.add_argument("--list", action="store_true", help="列出可用音色")

    args = parser.parse_args()

    if args.list:
        print("可用音色:")
        print(list_voices())
        return

    if not args.text:
        interactive_mode()
        return

    text_path = Path(args.text)
    text = args.text
    if text_path.exists() and text_path.is_file():
        text = text_path.read_text(encoding="utf-8").strip()

    if args.play:
        play(text, args.voice, speed=args.speed, instruct=args.instruct, language=args.lang)
        print(f"播放完成 (音色: {args.voice})")
    else:
        path = tts(text, args.voice, speed=args.speed, instruct=args.instruct, language=args.lang, output=args.output)
        print(f"已保存: {path} (音色: {args.voice})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
