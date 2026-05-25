import sys
import argparse
from pathlib import Path

from mlx_audio.tts.utils import load_model

MODEL_PATH = "/Users/mac/.cache/huggingface/hub/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
# DEFAULT_INSTRUCT = "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果"
DEFAULT_INSTRUCT = "一位35到45岁的成年女性），声音沉稳厚重，磁性且吐字极其清晰。语气中带有强烈的专业权威感和多年的行业经验沉淀。语速中等，节奏从容不迫，娓娓道来。当前正在录制高级技术干货教学视频，语气中带有一种循循善诱的亲和力和耐心，既硬核又不生硬，能够让听众保持高度专注。"

DEFAULT_SAVE_WAV = True
DEFAULT_PLAY = False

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
        print("正在加载 Qwen3-TTS-VoiceDesign 模型...", file=sys.stderr)
        _model = load_model(MODEL_PATH)
        print("模型加载完成", file=sys.stderr)
    return _model


def _save_wav(path, audio, sr):
    import numpy as np
    from mlx_audio.audio_io import write as audio_write
    audio_write(path, np.array(audio), sr, format="wav")


def design_voice(text: str, instruct: str, language: str = "auto", output: str = None):
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    results = list(model.generate(
        text=text,
        instruct=instruct,
        lang_code=lang,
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
        output_dir = Path("./outputs/voice")
        output_dir.mkdir(parents=True, exist_ok=True)
        name = text[:20].replace(" ", "_")
        path = output_dir / f"{name}_designed.wav"
        _save_wav(str(path), audio, sr)
        return str(path)


def play_design(text: str, instruct: str, language: str = "auto"):
    import sounddevice as sd
    import numpy as np
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    results = list(model.generate(
        text=text,
        instruct=instruct,
        lang_code=lang,
        verbose=False,
    ))
    audio = np.array(results[0].audio, dtype=np.float32)
    sr = results[0].sample_rate
    sd.play(audio, sr)
    sd.wait()


def play_design_streaming(text: str, instruct: str, language: str = "auto", interval: float = 1.0):
    import threading
    import queue
    import sounddevice as sd
    import numpy as np

    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    gen = model.generate(
        text=text,
        instruct=instruct,
        lang_code=lang,
        verbose=False,
        stream=True,
        streaming_interval=interval,
    )

    audio_queue = queue.Queue(maxsize=8)

    def _player():
        stream = None
        try:
            while True:
                item = audio_queue.get()
                if item is None:
                    break
                audio, sr = item
                if stream is None:
                    stream = sd.OutputStream(samplerate=sr, channels=1, dtype='float32')
                    stream.start()
                stream.write(audio)
        finally:
            if stream:
                stream.stop()
                stream.close()

    t = threading.Thread(target=_player, daemon=True)
    t.start()

    try:
        for chunk in gen:
            audio = np.array(chunk.audio, dtype=np.float32)
            audio_queue.put((audio, chunk.sample_rate))
    finally:
        audio_queue.put(None)
        t.join()


def list_languages():
    lines = []
    for key, val in LANG_MAP.items():
        if key != val:
            lines.append(f"  {key:12s} -> {val}")
    return "\n".join(lines)


def interactive_mode():
    import sounddevice as sd
    import numpy as np

    print("=" * 50)
    print("Qwen3-TTS VoiceDesign 交互模式")
    print("=" * 50)
    print()
    print("命令说明:")
    print("  输入文字后按回车生成语音")
    print("  /i <描述>    - 设置声音描述（默认：温暖柔和的年轻女性声音）")
    print("  /l <语言>    - 设置语言（auto/zh/en/ja/ko/de/fr/ru/pt/es/it）")
    print("  /savewav     - 切换保存WAV模式（开/关）")
    print("  /play        - 切换播放模式（开/关）")
    print("  /save <路径> - 设置输出文件路径")
    print("  /help        - 显示此帮助")
    print("  /quit 或 /q  - 退出")
    print()

    current_instruct = DEFAULT_INSTRUCT
    current_language = "auto"
    current_output = None
    do_save = DEFAULT_SAVE_WAV
    do_play = DEFAULT_PLAY

    print(f"当前设置: 声音='{current_instruct}' | 语言={current_language} | 保存WAV={'开' if do_save else '关'} | 播放={'开' if do_play else '关'}")
    print()

    while True:
        try:
            user_input = input("请输入文字或文件路径: ").strip().strip("'").strip('"')

            if not user_input:
                continue

            text_path = Path(user_input)
            if text_path.exists() and text_path.is_file():
                text = text_path.read_text(encoding="utf-8").strip()
                print("正在生成语音...", file=sys.stderr)
                if do_play:
                    play_design(text, current_instruct, current_language)
                    print("播放完成")
                if do_save:
                    path = design_voice(text, current_instruct, current_language, current_output)
                    print(f"已保存: {path}")
                print()
                continue

            if user_input.startswith("/"):
                parts = user_input.split(None, 1)
                cmd = parts[0].lower()

                if cmd in ("/quit", "/q"):
                    print("退出交互模式")
                    break
                elif cmd == "/help":
                    print("\n命令说明:")
                    print("  /i <描述>    - 设置声音描述")
                    print("  /l <语言>    - 设置语言")
                    print("  /play        - 切换播放模式")
                    print("  /savewav     - 切换保存WAV模式")
                    print("  /save <路径> - 设置输出文件")
                    print("  /help        - 显示帮助")
                    print("  /quit        - 退出\n")
                elif cmd == "/savewav":
                    do_save = not do_save
                    print(f"保存WAV模式: {'开启' if do_save else '关闭'}\n")
                elif cmd == "/i" and len(parts) > 1:
                    current_instruct = parts[1]
                    print(f"声音描述已设置为: {current_instruct}\n")
                elif cmd == "/l" and len(parts) > 1:
                    lang = parts[1]
                    if lang in LANG_MAP:
                        current_language = lang
                        print(f"语言已设置为: {current_language}\n")
                    else:
                        print(f"不支持的语言: {lang}，使用 /help 查看可用语言\n")
                elif cmd == "/play":
                    do_play = not do_play
                    print(f"播放模式: {'开启' if do_play else '关闭'}\n")
                elif cmd == "/save" and len(parts) > 1:
                    current_output = parts[1]
                    print(f"输出文件已设置为: {current_output}\n")
                else:
                    print("未知命令，输入 /help 查看帮助\n")
                continue

            print("正在生成语音...", file=sys.stderr)

            if do_play:
                play_design(user_input, current_instruct, current_language)
                print("播放完成")
            if do_save:
                path = design_voice(user_input, current_instruct, current_language, current_output)
                print(f"已保存: {path}")
            print()

        except KeyboardInterrupt:
            print("\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}\n", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS VoiceDesign 语音合成工具")
    parser.add_argument("--text", help="要合成的文字内容")
    parser.add_argument("--instruct", default=DEFAULT_INSTRUCT, help="声音描述（如：温暖柔和的年轻女性声音）")
    parser.add_argument("--lang", "--language", default="auto", help="语言（auto/zh/en/ja/ko等）")
    parser.add_argument("--output", help="输出文件路径（默认保存到 ./output/voice/）")
    parser.add_argument("--play", action="store_true", help="直接播放声音而不保存文件")
    parser.add_argument("--list-languages", action="store_true", help="列出支持的语言")

    args = parser.parse_args()

    if args.list_languages:
        print("支持的语言:")
        print(list_languages())
        return

    if not args.text:
        interactive_mode()
        return

    if args.play:
        play_design(args.text, args.instruct, args.lang)
        print("播放完成")
    else:
        if DEFAULT_PLAY:
            play_design(args.text, args.instruct, args.lang)
            print("播放完成")
        if DEFAULT_SAVE_WAV:
            path = design_voice(args.text, args.instruct, args.lang, args.output)
            print(f"已保存: {path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
