"""
Qwen3.5-4B-OptiQ-4bit 本地聊天工具
开箱即用，自动加载已缓存的 MLX 模型

用法:
  python chat.py                                    # 交互式对话
  python chat.py "你好"                              # 一问一答
  python chat.py -s "你是鲁迅" "写首诗"              # 带系统提示词
  python chat.py --think "1+1=?"                    # 开启思维链显示
  python chat.py --speak "你好"                      # 边生成边朗读
  python chat.py --voice "低沉男声" --speak "你好"   # 自定义声音
  python chat.py --temp 0.5 "写个故事"               # 调整温度
  python chat.py --no-stream "快速回答"              # 非流式输出
"""
import re
import sys
import os
import queue
import subprocess
import threading
import argparse
import importlib.util
from pathlib import Path
import numpy as np

from mlx_lm import load, generate, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen3.5-4B-OptiQ-4bit"
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

CLONE_MODULE_PATH = Path(__file__).parent.parent / "mlx-audio" / "clone.py"
VOICEDESIGN_SCRIPT = Path(__file__).parent.parent / "mlx-audio" / "voicedesign.py"

DEFAULT_SYSTEM_PROMPT = "你是一个世界上最可的女孩子,名字叫小舞.总是喜欢撒娇卖萌"
SPEAK_ENABLED = True
SPEAK_STREAM_ENABLED = False
DEFAULT_VOICE_DESCRIPTION = "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果"
DEFAULT_REF_TEXT = "你好，我是小舞，跳舞的舞,很高兴和你聊天"
REF_AUDIO_PATH = Path("./outputs/voice/") / "chat_reference.wav"


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return THINK_RE.sub("", text).strip()


def extract_think(text: str) -> str | None:
    if "</think>" in text:
        return text.split("</think>", 1)[0].strip()
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def clean_text_for_tts(text: str) -> str:
    text = re.sub(r'（[^）]*）', '', text)
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'\*.*?\*', '', text)
    text = re.sub(r'【[^】]*】', '', text)
    return text.strip()


# ── TTS 朗读（懒加载 Clone） ──

_tts = None
_tts_mod = None
_audio_queue = queue.Queue(maxsize=32)
_player_thread = None
_worker_cancel = threading.Event()


def _fade_in(audio, sr, fade_ms=10):
    fade = min(int(sr * fade_ms / 1000), len(audio) // 4)
    for i in range(fade):
        audio[i] *= i / fade
    return audio


def _audio_player():
    import sounddevice as sd
    stream = None
    current_sr = None
    try:
        while True:
            item = _audio_queue.get()
            if item is None:
                break
            audio, sr = item
            peak = np.max(np.abs(audio))
            if peak > 0.95:
                audio = audio / peak * 0.95
            _fade_in(audio, sr)
            if stream is None or sr != current_sr:
                if stream:
                    stream.stop()
                    stream.close()
                stream = sd.OutputStream(samplerate=sr, channels=1, dtype='float32')
                stream.start()
                current_sr = sr
            stream.write(audio)
    finally:
        if stream:
            stream.stop()
            stream.close()


def _ensure_player():
    global _player_thread
    if _player_thread is None or not _player_thread.is_alive():
        _player_thread = threading.Thread(target=_audio_player, daemon=True)
        _player_thread.start()


def _load_tts():
    global _tts, _tts_mod
    if _tts is None:
        spec = importlib.util.spec_from_file_location("clone", CLONE_MODULE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _tts = mod.clone_voice_streaming
        _tts_mod = mod





def ensure_reference(voice_desc: str, ref_text: str):
    if REF_AUDIO_PATH.exists():
        return str(REF_AUDIO_PATH), ref_text

    REF_AUDIO_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("正在生成参考语音...", file=sys.stderr)
    result = subprocess.run([
        sys.executable, str(VOICEDESIGN_SCRIPT),
        "--text", ref_text,
        "--instruct", voice_desc,
        "--output", str(REF_AUDIO_PATH),
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"参考语音生成失败: {result.stderr.strip()}", file=sys.stderr)
        sys.exit(1)
    print(f"参考语音已生成: {REF_AUDIO_PATH}", file=sys.stderr)
    return str(REF_AUDIO_PATH), ref_text


def speak(text: str, voice_desc: str, ref_text: str, lang: str):
    if not text:
        return
    ref_audio, ref_text_val = ensure_reference(voice_desc, ref_text)
    _ensure_player()
    _load_tts()
    for audio_chunk, sr in _tts(clean_text_for_tts(text), ref_audio, ref_text_val, lang):
        _audio_queue.put((audio_chunk, sr))


def speak_streaming_start(voice_desc: str, ref_text: str, lang: str):
    global _worker_cancel
    _worker_cancel.set()
    _worker_cancel = threading.Event()

    ref_audio, ref_text_val = ensure_reference(voice_desc, ref_text)
    _ensure_player()
    _load_tts()

    q = queue.Queue(maxsize=4)
    cancel = _worker_cancel
    early_sent = False

    def _worker():
        _tts_mod.get_model()
        while not cancel.is_set():
            sentence = q.get()
            if sentence is None or cancel.is_set():
                break
            if sentence.strip():
                for audio_chunk, sr in _tts(clean_text_for_tts(sentence), ref_audio, ref_text_val, lang):
                    if cancel.is_set():
                        break
                    _audio_queue.put((audio_chunk, sr))

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    buf = ""

    def feed(text_chunk: str):
        nonlocal buf, early_sent
        buf += text_chunk
        if not early_sent and len(buf) >= 120:
            q.put(buf)
            early_sent = True
            buf = ""

    def finish():
        nonlocal buf
        if buf.strip():
            q.put(buf)
        q.put(None)

    return feed, finish


# ── LLM ──

_engine = None
_engine_ready = threading.Event()


def _bg_load():
    global _engine
    model, tokenizer = load(MODEL)
    _engine = (model, tokenizer)
    _engine_ready.set()


def load_engine():
    if _engine is not None:
        return _engine
    print(f"正在加载 {MODEL} ...", file=sys.stderr)
    t = threading.Thread(target=_bg_load, daemon=True)
    t.start()
    _engine_ready.wait()
    print("模型加载完成", file=sys.stderr)
    return _engine


def build_prompt(tokenizer, messages, *, enable_thinking):
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def generate_once(model, tokenizer, prompt_ids, args, on_chunk=None):
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)

    if args.no_stream or args.think:
        result = generate(
            model, tokenizer, prompt_ids,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        if on_chunk and not args.think:
            on_chunk(strip_think(result))
        return result
    else:
        print("🤖 ", end="", flush=True)
        full = ""
        think_ended = False
        for chunk in stream_generate(
            model, tokenizer, prompt_ids,
            max_tokens=args.max_tokens,
            sampler=sampler,
        ):
            print(chunk.text, end="", flush=True)
            full += chunk.text
            if on_chunk:
                if not think_ended and "</think>" in full:
                    think_ended = True
                if think_ended or "</think>" not in full:
                    on_chunk(chunk.text)
        print()
        return full


def single_shot(model, tokenizer, user_text: str, system: str | None, args):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_text})

    tokenized = build_prompt(tokenizer, messages, enable_thinking=args.think)

    using_stream = args.speak and not args.think and SPEAK_STREAM_ENABLED
    feed_fn = finish_fn = None
    if using_stream:
        feed_fn, finish_fn = speak_streaming_start(args.voice, args.ref_text, args.tts_lang)

    output = generate_once(model, tokenizer, tokenized, args, on_chunk=feed_fn)

    if finish_fn:
        finish_fn()

    clean = strip_think(output)

    if args.think:
        print()
        if thought := extract_think(output):
            print(f"💭 {thought}")
        print(f"\n{clean}")
    elif args.no_stream:
        print(output)

    print()

    if args.speak and clean and not using_stream:
        speak(clean, args.voice, args.ref_text, args.tts_lang)


def interactive_loop(args):
    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    print()
    print("输入 /exit 退出，/clear 清空，/system <提示词> 切换人格")
    print("   /speak on|off 朗读")
    print()

    model, tokenizer = None, None

    while True:
        try:
            text = input("👤 ").strip()
        except EOFError:
            break
        if not text:
            continue

        cmd = text.lower()
        if cmd in ("/exit", "/quit", "/bye"):
            break
        if cmd == "/clear":
            history.clear()
            if args.system:
                history.append({"role": "system", "content": args.system})
            print("对话已清空\n")
            continue
        if cmd == "/help":
            print(
                "/exit   退出\n"
                "/clear  清空历史\n"
                "/speak <on|off>  开关朗读\n"
                "/voice <描述>   声音描述\n"
                "/system <提示词>  更换系统提示词\n"
            )
            continue
        if text.startswith("/speak"):
            val = text[len("/speak"):].strip().lower()
            if val in ("on", "1", "true", "yes"):
                args.speak = True
                print("朗读已开启\n")
            elif val in ("off", "0", "false", "no"):
                args.speak = False
                print("朗读已关闭\n")
            continue
        if text.startswith("/voice "):
            args.voice = text[len("/voice "):].strip()
            print(f"声音已设置为: {args.voice}\n")
            continue
        if text.startswith("/system "):
            sys_prompt = text[len("/system "):]
            history[:] = [m for m in history if m["role"] != "system"]
            history.insert(0, {"role": "system", "content": sys_prompt})
            print(f"系统提示词已更新\n")
            continue

        # ── 正常对话 ──
        if model is None:
            model, tokenizer = load_engine()

        history.append({"role": "user", "content": text})
        tokenized = build_prompt(tokenizer, history, enable_thinking=args.think)

        using_stream = args.speak and not args.think and SPEAK_STREAM_ENABLED
        feed_fn = finish_fn = None
        if using_stream:
            feed_fn, finish_fn = speak_streaming_start(args.voice, args.ref_text, args.tts_lang)

        output = generate_once(model, tokenizer, tokenized, args, on_chunk=feed_fn)

        if finish_fn:
            finish_fn()

        clean = strip_think(output)

        if args.think:
            print()
            if thought := extract_think(output):
                print(f"💭 {thought}")
            print(f"\n{clean}")
        elif args.no_stream:
            print(clean)

        history.append({"role": "assistant", "content": clean})

        if args.speak and clean and not using_stream:
            speak(clean, args.voice, args.ref_text, args.tts_lang)

    print("\n再见！")


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3.5-4B 本地聊天工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("prompt", nargs="*", help="直接输入问题（留空进入交互模式）")
    parser.add_argument("--system", "-s", default=DEFAULT_SYSTEM_PROMPT, help="系统提示词")
    parser.add_argument("--think", action="store_true", help="开启思维链显示（同时关闭流式）")
    parser.add_argument("--speak", action="store_true", default=SPEAK_ENABLED, help="边生成边朗读（默认开启）")
    parser.add_argument("--no-speak", action="store_true", help="关闭朗读")
    parser.add_argument("--voice", default=DEFAULT_VOICE_DESCRIPTION, help=f"TTS 声音描述")
    parser.add_argument("--ref-text", default=DEFAULT_REF_TEXT, help="参考音频文本")
    parser.add_argument("--tts-lang", default="zh", help="TTS 语言 (默认: zh)")
    parser.add_argument("--temp", type=float, default=0.7, help="温度 (默认: 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p 采样 (默认: 0.9)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="最大生成 token 数 (默认: 4096)")
    parser.add_argument("--no-stream", action="store_true", help="关闭流式输出")
    parser.add_argument("--model", default=MODEL, help=f"模型标识 (默认: {MODEL})")

    args = parser.parse_args()
    if args.no_speak:
        args.speak = False
    globals()["MODEL"] = args.model

    if args.prompt:
        model, tokenizer = load_engine()
        single_shot(model, tokenizer, " ".join(args.prompt), args.system, args)
    else:
        interactive_loop(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n再见！")
        sys.exit(0)
