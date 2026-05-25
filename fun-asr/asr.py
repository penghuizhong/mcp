import sys
import threading
import time
from pathlib import Path

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

MODEL_NAME = "iic/SenseVoiceSmall"
OUTPUT_DIR = Path("./outputs")

_model = None


def get_model():
    global _model
    if _model is None:
        print("正在加载 SenseVoice 模型...", file=sys.stderr)
        _model = AutoModel(
            model=MODEL_NAME,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="mps",
        )
        print("模型加载完成", file=sys.stderr)
    return _model


def _progress_spinner(stop_event):
    chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    i = 0
    while not stop_event.is_set():
        print(f"\r  {chars[i % len(chars)]} 正在转写...", end="", flush=True, file=sys.stderr)
        i += 1
        time.sleep(0.1)


def _save_md(path, text):
    lines = [
        "# 转录结果",
        "",
        "---",
        "",
        text,
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def transcribe(audio: str, language: str = "zh", output: str = None, quiet: bool = False):
    model = get_model()

    if not quiet:
        print(f"正在转写: {audio}", file=sys.stderr)

    if not quiet:
        stop_event = threading.Event()
        spinner = threading.Thread(target=_progress_spinner, args=(stop_event,), daemon=True)
        spinner.start()

    result = model.generate(
        input=audio,
        use_itn=True,
        batch_size_s=120,
        merge_vad=True,
    )

    if not quiet:
        stop_event.set()
        spinner.join()
        print(f"\r  ✓ 转写完成", file=sys.stderr)

    text = rich_transcription_postprocess(result[0]["text"])

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _save_md(str(out_path), text)
        print(f"已保存: {out_path}", file=sys.stderr)

    return text


def interactive():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n🎧 SenseVoice 语音转文字工具 (阿里千问)")
    print(f"输出目录: {OUTPUT_DIR.absolute()}")
    print("输入 Ctrl+C 退出\n")

    while True:
        try:
            audio = input("📂 音频路径: ").strip().strip("'").strip('"')
            if not audio:
                continue
            p = Path(audio)
            if not p.exists():
                print("❌ 文件不存在\n")
                continue

            out_path = str(OUTPUT_DIR / f"{p.stem}.md")

            transcribe(
                str(p),
                output=out_path,
                quiet=True,
            )

            print(f"已保存: {out_path}\n")

        except KeyboardInterrupt:
            print("\n\n退出")
            sys.exit(0)
        except Exception as e:
            print(f"❌ 错误: {e}\n")


def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python asr.py audio.wav                     # 转写音频，输出到 ./outputs/")
        print("  python asr.py audio.wav -o custom.md        # 指定输出文件名")
        print("  python asr.py --interactive                 # 交互模式")
        sys.exit(0)

    audio = None
    output = None
    quiet = False
    text_args = sys.argv[1:]

    if "--interactive" in text_args:
        interactive()

    if "-o" in text_args:
        idx = text_args.index("-o")
        output = text_args[idx + 1]
        text_args = text_args[:idx] + text_args[idx + 2:]

    if "--quiet" in text_args:
        quiet = True
        text_args.remove("--quiet")

    audio = text_args[0] if text_args else None

    if not audio:
        print("错误: 请提供音频文件路径")
        sys.exit(1)

    if not output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        audio_name = Path(audio).stem
        output = str(OUTPUT_DIR / f"{audio_name}.md")

    transcribe(
        audio,
        output=output,
        quiet=quiet,
    )

    print(f"已保存: {output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出")
        sys.exit(0)
