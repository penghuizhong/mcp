import argparse
import sys
from pathlib import Path

from mlx_audio.stt.utils import load_model

MODEL_PATH = "/Users/mac/.cache/huggingface/hub/Qwen3-ForcedAligner-0.6B-8bit"
DEFAULT_OUTPUT_PATH = "./outputs/subtitle/"
MIN_SENTENCE_DURATION = 1.5
MAX_SENTENCE_DURATION = 8.0
MIN_GAP = 0.1

LANG_MAP = {
    "auto": "Chinese",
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
        print("正在加载 Qwen3-ForcedAligner 模型...", file=sys.stderr)
        _model = load_model(MODEL_PATH)
        print("模型加载完成", file=sys.stderr)
    return _model


def align(audio: str, text: str, language: str = "Chinese"):
    model = get_model()
    lang = LANG_MAP.get(language.lower(), language.capitalize())
    result = model.generate(audio, text, language=lang)
    return result


def _match_item(item_text: str, original: str, start: int) -> int:
    if not item_text or not original:
        return -1

    for offset in (0, -1, -2, 1, 2):
        pos = max(0, start + offset)
        if original[pos:pos + len(item_text)] == item_text:
            return pos

    cleaned = item_text.replace('\u2581', '').replace('\u2580', '').strip()
    if cleaned and cleaned != item_text:
        for offset in (0, -1, 1):
            pos = max(0, start + offset)
            if original[pos:pos + len(cleaned)] == cleaned:
                return pos

    if len(item_text) > 1:
        end = min(len(original), start + len(item_text) + 5)
        for i in range(max(0, start - 3), end):
            if original[i:i + len(item_text)] == item_text:
                return i
            if cleaned and len(cleaned) > 1 and original[i:i + len(cleaned)] == cleaned:
                return i

    ch = (cleaned or item_text)[0]
    for i in range(max(0, start - 2), min(len(original), start + 3)):
        if original[i] == ch:
            return i
    return -1


def _clean_item_text(t: str) -> str:
    return t.replace('\u2581', '').replace('\u2580', '').strip()


def sentences_from_items(items, original_text: str):
    sentence_ends = set("。！？.!?；;")

    char_to_item = [-1] * len(original_text)
    last_pos = 0

    for item_idx, item in enumerate(items):
        pos = _match_item(item.text, original_text, last_pos)
        if pos >= 0:
            end_pos = min(pos + len(_clean_item_text(item.text) or item.text), len(original_text))
            for i in range(pos, end_pos):
                if char_to_item[i] < 0:
                    char_to_item[i] = item_idx
            last_pos = pos + 1 if end_pos <= pos else end_pos

    last = -1
    for i in range(len(char_to_item)):
        if char_to_item[i] >= 0:
            last = char_to_item[i]
        elif last >= 0:
            char_to_item[i] = last

    first = -1
    for i in range(len(char_to_item) - 1, -1, -1):
        if char_to_item[i] >= 0:
            first = char_to_item[i]
        elif first >= 0 and char_to_item[i] < 0:
            char_to_item[i] = first

    def _segment_timing(seg_start, seg_end):
        """Get start/end time for a character range by averaging boundary items."""
        ids = sorted(set(
            char_to_item[j]
            for j in range(seg_start, seg_end)
            if char_to_item[j] >= 0
        ))
        if not ids:
            return None, None
        start_time = items[ids[0]].start_time
        end_time = items[ids[-1]].end_time
        return start_time, end_time

    def _build_segment(seg_start, seg_end):
        seg_text = original_text[seg_start:seg_end].strip()
        if not seg_text:
            return None
        start_time, end_time = _segment_timing(seg_start, seg_end)
        if start_time is None:
            return None
        return {"text": seg_text, "start": start_time, "end": end_time}

    sentences = []
    seg_start = 0
    for i, ch in enumerate(original_text):
        if ch in sentence_ends:
            seg = _build_segment(seg_start, i + 1)
            if seg:
                sentences.append(seg)
            seg_start = i + 1

    seg = _build_segment(seg_start, len(original_text))
    if seg:
        sentences.append(seg)

    return sentences


def _clamp_overlap(sentences):
    """Ensure no time overlap between consecutive sentences."""
    if not sentences:
        return
    prev_end = 0.0
    for seg in sentences:
        if seg["start"] < prev_end:
            seg["start"] = prev_end
        if seg["end"] < seg["start"] + MIN_GAP:
            seg["end"] = seg["start"] + MIN_GAP
        prev_end = seg["end"]


def _split_long_sentences(sentences):
    """Split sentences exceeding MAX_SENTENCE_DURATION at natural break points."""
    out = []
    natural_breaks = set("，,、；; ")
    for seg in sentences:
        duration = seg["end"] - seg["start"]
        if duration <= MAX_SENTENCE_DURATION or len(seg["text"]) < 10:
            out.append(seg)
            continue

        text = seg["text"]
        best_pos = -1
        for ch in natural_breaks:
            pos = text.rfind(ch, 0, len(text) // 2)
            if pos > best_pos:
                best_pos = pos

        if best_pos < 1:
            best_pos = len(text) // 2

        left_text = text[:best_pos + 1].strip()
        right_text = text[best_pos + 1:].strip()
        if not left_text or not right_text:
            out.append(seg)
            continue

        ratio = len(left_text) / len(text)
        split_time = seg["start"] + (seg["end"] - seg["start"]) * ratio

        out.append({"text": left_text, "start": seg["start"], "end": split_time})
        out.append({"text": right_text, "start": split_time, "end": seg["end"]})

    return out


def generate(audio: str, text: str, language: str = "Chinese", output: str = None, fmt: str = "srt"):
    result = align(audio, text, language)
    sentences = sentences_from_items(result.items, text)
    sentences = _split_long_sentences(sentences)
    _clamp_overlap(sentences)

    if output:
        out_path = Path(output)
    else:
        output_dir = Path(DEFAULT_OUTPUT_PATH)
        output_dir.mkdir(parents=True, exist_ok=True)
        name = Path(audio).stem
        ext = "vtt" if fmt == "vtt" else "srt"
        out_path = output_dir / f"{name}.{ext}"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "vtt":
        _write_vtt(sentences, str(out_path))
    else:
        _write_srt(sentences, str(out_path))

    return str(out_path)


def _format_ts(seconds: float, fmt: str = "srt") -> str:
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    ts = f"{h:02d}:{m:02d}:{s:06.3f}"
    return ts.replace(".", ",") if fmt == "srt" else ts


def _write_srt(sentences, path):
    lines = []
    for i, seg in enumerate(sentences, 1):
        lines.append(str(i))
        lines.append(f"{_format_ts(seg['start'], 'srt')} --> {_format_ts(seg['end'], 'srt')}")
        lines.append(seg["text"])
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _write_vtt(sentences, path):
    lines = ["WEBVTT", ""]
    for seg in sentences:
        lines.append(f"{_format_ts(seg['start'], 'vtt')} --> {_format_ts(seg['end'], 'vtt')}")
        lines.append(seg["text"])
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def interactive():
    print("\nQwen3-ForcedAligner 字幕生成工具")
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

            text = input("请输入语音文本；").strip().strip("'").strip('"')
            if not text:
                continue
            text_path = Path(text)
            if text_path.exists() and text_path.is_file():
                text = text_path.read_text(encoding="utf-8").strip()

            path = generate(audio, text)
            print(f"已保存: {path}\n")

        except KeyboardInterrupt:
            print("\n退出")
            sys.exit(0)
        except Exception as e:
            print(f"错误: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ForcedAligner 字幕生成工具")
    parser.add_argument("audio", nargs="?", help="语音文件路径")
    parser.add_argument("--text", help="语音对应的文本内容")
    parser.add_argument("--lang", default="Chinese", help="语言 (默认: Chinese)")
    parser.add_argument("--format", choices=["srt", "vtt"], default="srt", help="字幕格式 (默认: srt)")
    parser.add_argument("-o", "--output", help="输出文件路径")
    parser.add_argument("--max-duration", type=float, default=MAX_SENTENCE_DURATION, help="单条字幕最大时长秒数 (默认: 8.0)")
    args = parser.parse_args()

    if args.max_duration != MAX_SENTENCE_DURATION:
        globals()["MAX_SENTENCE_DURATION"] = args.max_duration

    if not args.audio or not args.text:
        interactive()
        return

    path = generate(args.audio, args.text, args.lang, args.output, args.format)
    print(f"已保存: {path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出", file=sys.stderr)
        sys.exit(0)
