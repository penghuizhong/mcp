import sys
import argparse
from pathlib import Path

from mlx_audio.tts.utils import load_model

MODEL_PATH = "/Users/mac/.cache/huggingface/hub/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_OUTPUT_PATH = "./outputs/voice/"
DEFAULT_REF_AUDIO = None
DEFAULT_REF_TEXT = None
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
        print("正在加载 Qwen3-TTS-Base 模型...", file=sys.stderr)
        _model = load_model(MODEL_PATH)
        print("模型加载完成", file=sys.stderr)
    return _model


def _pad_audio(audio, sr, pad_sec=0.3):
    import numpy as np
    pad = int(sr * pad_sec)
    return np.concatenate([np.asarray(audio, dtype=np.float32), np.zeros(pad, dtype=np.float32)])


def _save_wav(path, audio, sr):
    import numpy as np
    from mlx_audio.audio_io import write as audio_write
    audio_write(path, np.asarray(audio, dtype=np.float32), sr, format="wav")


def clone_voice(text: str, ref_audio: str, ref_text: str, language: str = "auto", output: str = None):
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    results = list(model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        lang_code=lang,
        verbose=False,
    ))
    audio = _pad_audio(results[0].audio, results[0].sample_rate)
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
        path = output_dir / f"{name}_cloned.wav"
        _save_wav(str(path), audio, sr)
        return str(path)


def clone_voice_x_vector(text: str, ref_audio: str, language: str = "auto", output: str = None):
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    results = list(model.generate(
        text=text,
        ref_audio=ref_audio,
        x_vector_only_mode=True,
        lang_code=lang,
        verbose=False,
    ))
    audio = _pad_audio(results[0].audio, results[0].sample_rate)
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
        path = output_dir / f"{name}_cloned_xvector.wav"
        _save_wav(str(path), audio, sr)
        return str(path)


def play_clone(text: str, ref_audio: str, ref_text: str, language: str = "auto"):
    import sounddevice as sd
    import numpy as np
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    results = list(model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        lang_code=lang,
        verbose=False,
    ))
    audio = _pad_audio(results[0].audio, results[0].sample_rate)
    sr = results[0].sample_rate
    sd.play(audio, sr)
    sd.wait()


def clone_voice_streaming(text: str, ref_audio: str, ref_text: str, language: str = "auto", interval: float = 2.0):
    import numpy as np
    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    gen = model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        lang_code=lang,
        verbose=False,
        stream=True,
        streaming_interval=interval,
    )

    last_sr = None
    for chunk in gen:
        audio = np.array(chunk.audio, dtype=np.float32)
        last_sr = chunk.sample_rate
        yield audio, last_sr

    if last_sr:
        yield _pad_audio(np.array([], dtype=np.float32), last_sr), last_sr


def play_clone_streaming(text: str, ref_audio: str, ref_text: str, language: str = "auto", interval: float = 1.0):
    import threading
    import queue
    import sounddevice as sd
    import numpy as np

    model = get_model()
    lang = LANG_MAP.get(language.lower(), "auto")

    gen = model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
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

    last_sr = None
    try:
        for chunk in gen:
            audio = np.array(chunk.audio, dtype=np.float32)
            last_sr = chunk.sample_rate
            audio_queue.put((audio, last_sr))
    finally:
        if last_sr:
            audio_queue.put((_pad_audio(np.array([], dtype=np.float32), last_sr), last_sr))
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

    print("\nQwen3-TTS-Base 声音克隆工具")
    print(f"默认输出路径: {Path(DEFAULT_OUTPUT_PATH).absolute()}")
    print()
    print("命令说明:")
    print("  输入文字后按回车生成语音")
    print("  /ra <路径>   - 设置参考音频路径")
    print("  /rt <文本>   - 设置参考音频对应的文本")
    print("  /xvector     - 切换 x-vector 模式（开/关）")
    print("  /l <语言>    - 设置语言（auto/zh/en/ja/ko等）")
    print("  /savewav     - 切换保存WAV模式（开/关）")
    print("  /play        - 切换播放模式（开/关）")
    print("  /o <路径>    - 设置输出文件路径")
    print("  /help        - 显示此帮助")
    print("  /quit 或 /q  - 退出")
    print()

    current_ref_audio = DEFAULT_REF_AUDIO
    current_ref_text = DEFAULT_REF_TEXT
    current_language = "auto"
    current_output = None
    do_save = DEFAULT_SAVE_WAV
    do_play = DEFAULT_PLAY
    x_vector_only = False

    if current_ref_audio is None:
        while True:
            raw = input("请输入参考语音路径；").strip().strip("'").strip('"')
            if not raw:
                continue
            p = Path(raw)
            if p.exists():
                current_ref_audio = str(p)
                break
            print("文件不存在\n")

    if current_ref_text is None:
        while True:
            raw = input("请输入参考文本路径；").strip().strip("'").strip('"')
            if not raw:
                continue
            rt_path = Path(raw)
            if rt_path.exists() and rt_path.is_file():
                current_ref_text = rt_path.read_text(encoding="utf-8").strip()
                break
            current_ref_text = raw
            break

    print(f"当前设置: 参考音频={current_ref_audio} | 语言={current_language} | 保存WAV={'开' if do_save else '关'} | 播放={'开' if do_play else '关'} | x-vector={'开' if x_vector_only else '关'}")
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
                    play_clone(text, current_ref_audio, current_ref_text, current_language)
                    print("播放完成")
                if do_save:
                    if x_vector_only:
                        path = clone_voice_x_vector(text, current_ref_audio, current_language, current_output)
                    else:
                        if not current_ref_text:
                            print("错误: 保存模式需要设置参考音频文本 (/rt <文本>)\n")
                            continue
                        path = clone_voice(text, current_ref_audio, current_ref_text, current_language, current_output)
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
                    print("  /ra <路径>   - 设置参考音频路径")
                    print("  /rt <文本>   - 设置参考音频文本")
                    print("  /xvector     - 切换 x-vector 模式")
                    print("  /l <语言>    - 设置语言")
                    print("  /savewav     - 切换保存WAV模式")
                    print("  /play        - 切换播放模式")
                    print("  /o <路径>    - 设置输出文件路径")
                    print("  /help        - 显示帮助")
                    print("  /quit        - 退出\n")
                elif cmd == "/ra" and len(parts) > 1:
                    p = Path(parts[1])
                    if p.exists():
                        current_ref_audio = str(p)
                        print(f"参考音频已设置为: {current_ref_audio}\n")
                    else:
                        print(f"文件不存在: {parts[1]}\n")
                elif cmd == "/rt" and len(parts) > 1:
                    current_ref_text = parts[1]
                    print(f"参考音频文本已设置为: {current_ref_text}\n")
                elif cmd == "/xvector":
                    x_vector_only = not x_vector_only
                    print(f"x-vector模式: {'开启' if x_vector_only else '关闭'}\n")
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
            if not current_ref_audio:
                print("错误: 请先设置参考音频路径 (/ra <路径>)\n")
                continue

            if do_play and not current_ref_text:
                print("错误: 播放模式需要设置参考音频文本 (/rt <文本>)\n")
                continue

            print("正在生成语音...", file=sys.stderr)

            if do_play:
                play_clone(text, current_ref_audio, current_ref_text, current_language)
                print("播放完成")
            if do_save:
                if x_vector_only:
                    path = clone_voice_x_vector(text, current_ref_audio, current_language, current_output)
                else:
                    if not current_ref_text:
                        print("错误: 保存模式需要设置参考音频文本 (/rt <文本>)\n")
                        continue
                    path = clone_voice(text, current_ref_audio, current_ref_text, current_language, current_output)
                print(f"已保存: {path}")
            print()

        except KeyboardInterrupt:
            print("\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS-Base 声音克隆工具")
    parser.add_argument("--text", help="要合成的文字内容（或文本文件路径）")
    parser.add_argument("--ref-audio", help="参考音频路径")
    parser.add_argument("--ref-text", help="参考音频对应的文本")
    parser.add_argument("--lang", "--language", default="auto", help="语言（auto/zh/en/ja/ko等）")
    parser.add_argument("--output", "-o", help="输出文件路径（默认保存到 ./outputs/voice/）")
    parser.add_argument("--play", action="store_true", help="直接播放声音而不保存文件")
    parser.add_argument("--x-vector-only", action="store_true", help="仅使用 x-vector 模式")
    parser.add_argument("--list-languages", action="store_true", help="列出支持的语言")

    args = parser.parse_args()

    if args.list_languages:
        print("支持的语言:")
        print(list_languages())
        return

    if not args.text:
        interactive_mode()
        return

    text_path = Path(args.text)
    text = args.text
    if text_path.exists() and text_path.is_file():
        text = text_path.read_text(encoding="utf-8").strip()

    if not args.ref_audio:
        print("错误: 请提供参考音频 (--ref-audio)", file=sys.stderr)
        sys.exit(1)

    if args.play:
        if not args.ref_text:
            print("错误: 播放模式需要提供参考音频文字 (--ref-text)", file=sys.stderr)
            sys.exit(1)
        play_clone(text, args.ref_audio, args.ref_text, args.lang)
        print("播放完成")
    elif args.x_vector_only:
        path = clone_voice_x_vector(text, args.ref_audio, args.lang, args.output)
        print(f"已保存: {path}")
    else:
        if not args.ref_text:
            print("错误: 请提供参考音频文字 (--ref-text)", file=sys.stderr)
            sys.exit(1)
        path = clone_voice(text, args.ref_audio, args.ref_text, args.lang, args.output)
        print(f"已保存: {path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
