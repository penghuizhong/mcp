"""
共享模型管理 — terminal.py / mcp_server.py / webui.py 共用
"""

import sys
import subprocess
import threading
import importlib.util
from pathlib import Path

MCP_DIR = Path(__file__).parent
OUTPUT_DIR = MCP_DIR / "outputs"
VOICEDESIGN_SCRIPT = MCP_DIR / "mlx-audio" / "voicedesign.py"
REF_AUDIO_PATH = OUTPUT_DIR / "chat_reference.wav"
REF_AUDIO_TEXT = "你好，我是小舞，很高兴和你聊天"
DEFAULT_VOICE_DESC = "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果"

_model_cache = {}
_model_lock = threading.Lock()


def _import_module(rel_path: str):
    path = MCP_DIR / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_tts(kind: str):
    key = f"tts_{kind}"
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]
        for k in list(_model_cache):
            if k.startswith("tts_"):
                del _model_cache[k]
        if kind == "design":
            mod = _import_module("mlx-audio/voicedesign.py")
            fn = mod.design_voice
        elif kind == "clone":
            mod = _import_module("mlx-audio/clone.py")
            fn = mod.clone_voice
        elif kind == "custom":
            mod = _import_module("mlx-audio/custom.py")
            fn = mod.tts
        else:
            raise ValueError(f"Unknown TTS kind: {kind}")
        _model_cache[key] = fn
        return fn


def load_asr():
    key = "asr"
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]
        mod = _import_module("mlx-audio/asr.py")
        _model_cache[key] = mod.transcribe
        return mod.transcribe


def load_aligner():
    key = "aligner"
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]
        mod = _import_module("mlx-audio/subtitle.py")
        _model_cache[key] = mod.generate
        return mod.generate


def load_llm():
    key = "llm"
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]
        mod = _import_module("mlx-lm/chat.py")
        model, tokenizer = mod.load_engine()
        _model_cache[key] = (mod, model, tokenizer)
        return mod, model, tokenizer


def ensure_reference():
    if REF_AUDIO_PATH.exists():
        return str(REF_AUDIO_PATH), REF_AUDIO_TEXT

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("正在生成参考语音...", file=sys.stderr)
    result = subprocess.run([
        sys.executable, str(VOICEDESIGN_SCRIPT),
        "--text", REF_AUDIO_TEXT,
        "--instruct", DEFAULT_VOICE_DESC,
        "--output", str(REF_AUDIO_PATH),
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"参考语音生成失败: {result.stderr.strip()}", file=sys.stderr)
        return None, None
    print(f"参考语音已生成: {REF_AUDIO_PATH}", file=sys.stderr)
    return str(REF_AUDIO_PATH), REF_AUDIO_TEXT
