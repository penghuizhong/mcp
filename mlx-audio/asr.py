import sys
import argparse
import threading
import time
from pathlib import Path

from mlx_audio.stt.utils import load_model

# 可用模型有Qwen3-ASR-0.6B-8bit、Qwen3-ASR-0.6B-4bit、Qwen3-ASR-1.7B-8bit
#           此模型平衡              此模型快            此模型精度最好但慢 
MODEL_PATH = "/Users/mac/.cache/huggingface/hub/Qwen3-ASR-0.6B-8bit"
DEFAULT_OUTPUT_PATH = "./outputs/text/"
DEFAULT_LANG = "zh"

_model = None


def get_model():
    global _model
    if _model is None:
        print("正在加载 Qwen3-ASR-0.6B-8bit 模型...", file=sys.stderr)
        _model = load_model(MODEL_PATH)
        print("模型加载完成", file=sys.stderr)
    return _model


def _progress_spinner(stop_event):
    chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    i = 0
    while not stop_event.is_set():
        print(f"\r  {chars[i % len(chars)]} 正在转写...", end="", flush=True, file=sys.stderr)
        i += 1
        time.sleep(0.1)


def _save_md(path, text, detected_lang):
    lines = [
        "# 语音转写结果",
        "",
        f"- **语言**: {detected_lang}",
        "",
        "---",
        "",
        text,
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def transcribe(audio: str, language: str = "auto", output: str = None, quiet: bool = False):
    model = get_model()
    lang = "Chinese" if language.lower() in ("zh", "chinese", "auto") else language.capitalize()

    if not quiet:
        print(f"正在转写: {audio}", file=sys.stderr)

    chunk_dur = 30.0

    if not quiet:
        stop_event = threading.Event()
        spinner = threading.Thread(target=_progress_spinner, args=(stop_event,), daemon=True)
        spinner.start()

    result = model.generate(
        audio,
        language=lang,
        chunk_duration=chunk_dur,
        verbose=False,
    )

    if not quiet:
        stop_event.set()
        spinner.join()
        print(f"\r  ✓ 转写完成", file=sys.stderr)

    text = result.text
    detected_lang = result.language if hasattr(result, 'language') else lang
    if isinstance(detected_lang, list):
        detected_lang = detected_lang[0] if detected_lang else lang

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_md(str(out_path), text, detected_lang)
        print(f"已保存: {out_path}", file=sys.stderr)

    return text, detected_lang


def interactive_mode():
    print("\nQwen3-ASR 语音转文字工具")
    print(f"默认输出路径: {Path(DEFAULT_OUTPUT_PATH).absolute()}")
    print("输入 Ctrl+C 退出\n")

    while True:
        try:
            audio = input("请输入语音路径；").strip().strip("'").strip('"')
            if not audio:
                continue
            p = Path(audio)
            if not p.exists():
                print("文件不存在\n")
                continue

            out_path = str(Path(DEFAULT_OUTPUT_PATH) / f"{p.stem}.md")
            Path(DEFAULT_OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

            transcribe(str(p), language=DEFAULT_LANG, output=out_path, quiet=True)
            print(f"已保存: {out_path}\n")

        except KeyboardInterrupt:
            print("\n退出")
            sys.exit(0)
        except Exception as e:
            print(f"错误: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ASR 语音转文字工具")
    parser.add_argument("audio", nargs="?", help="音频文件路径")
    parser.add_argument("-o", "--output", help="输出文件路径（默认保存到 ./outputs/audio/）")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="语言（默认: zh）")
    parser.add_argument("--quiet", action="store_true", help="安静模式，不显示进度")

    args = parser.parse_args()

    if not args.audio:
        interactive_mode()
        return

    if not args.output:
        audio_name = Path(args.audio).stem
        args.output = str(Path(DEFAULT_OUTPUT_PATH) / f"{audio_name}.md")

    transcribe(args.audio, language=args.lang, output=args.output, quiet=args.quiet)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
