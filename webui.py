"""
MCP Tools WebUI — Gradio 统一入口
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

import gradio as gr

from model_manager import (
    MCP_DIR, OUTPUT_DIR,
    load_tts, load_asr, load_aligner, load_llm,
    ensure_reference,
)

def _chat_respond(message, history):
    mod, model, tokenizer = load_llm()
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    msgs = [{"role": "system", "content": "你是一个温柔可爱的女孩子，名字叫小舞，总是用撒娇的语气说话。"}]
    for h in history:
        msgs.append(h)

    prompt_ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    sampler = make_sampler(temp=0.7, top_p=0.9)

    for chunk in stream_generate(model, tokenizer, prompt_ids, max_tokens=4096, sampler=sampler):
        history[-1]["content"] += chunk.text
        yield history


def _chat_speak(text):
    if not text:
        return None
    try:
        fn = load_tts("clone")
        ref_audio, ref_text = ensure_reference()
        if not ref_audio or not ref_text:
            return None
        path = fn(text, ref_audio, ref_text, language="zh")
        return path
    except Exception as e:
        print(f"朗读错误: {e}", file=sys.stderr)
        return None


def _build_chat_tab():
    chatbot = gr.Chatbot(label="对话", height=400)
    msg = gr.Textbox(label="输入", placeholder="按回车发送...")
    with gr.Row():
        speak_btn = gr.Button("🔊 朗读回复", variant="secondary")
        clear_btn = gr.Button("清空", variant="secondary")
    speak_status = gr.Markdown("🔊 朗读模式：已开启 · 点击按钮朗读最后一条回复", visible=True)
    speak_audio = gr.Audio(label="朗读", autoplay=True, visible=False)

    def respond(message, history):
        if not message:
            yield history
            return
        async_gen = _chat_respond(message, history)
        yield from async_gen
        msg_val = ""

    msg.submit(respond, [msg, chatbot], [chatbot])
    msg.submit(lambda: "", None, msg)

    def do_speak(history):
        if not history:
            return gr.update(visible=False)
        last = history[-1]
        if last.get("role") != "assistant":
            return gr.update(visible=False)
        content = last.get("content", "")
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    parts.append(c.get("text", ""))
                else:
                    parts.append(str(c))
            content = "".join(parts)
        if not content.strip():
            return gr.update(visible=False)
        path = _chat_speak(content)
        if path:
            return gr.update(value=path, visible=True)
        return gr.update(visible=False)

    speak_btn.click(do_speak, chatbot, speak_audio)
    clear_btn.click(lambda: ([], gr.update(visible=False)), None, [chatbot, speak_audio])

    return chatbot


# ── 语音设计 Tab ──

def _build_design_tab():
    text = gr.Textbox(label="文本内容", lines=4, placeholder="输入要合成的文字...")
    instruct = gr.Textbox(
        label="声音描述",
        lines=2,
        placeholder="如：温暖柔和的年轻女性声音",
        value="温暖柔和的年轻女性声音",
    )
    btn_gen = gr.Button("生成并试听", variant="primary")
    audio_out = gr.Audio(label="结果", autoplay=True)
    status = gr.Textbox(label="状态", interactive=False)

    def generate(text, instruct):
        if not text:
            return None, "请输入文本"
        try:
            fn = load_tts("design")
            path = fn(text, instruct, language="zh")
            return path, f"已保存: {path}"
        except Exception as e:
            return None, f"错误: {e}"

    btn_gen.click(generate, [text, instruct], [audio_out, status])


# ── 声音克隆 Tab ──

def _build_clone_tab():
    text = gr.Textbox(label="文本内容", lines=4, placeholder="输入要合成的文字...")
    ref_audio = gr.Audio(label="参考音频", type="filepath")
    ref_text = gr.Textbox(label="参考音频文本", lines=2, placeholder="参考音频对应的文字...")
    btn_gen = gr.Button("生成并试听", variant="primary")
    audio_out = gr.Audio(label="结果", autoplay=True)
    status = gr.Textbox(label="状态", interactive=False)

    def generate(text, ref_audio, ref_text):
        if not text:
            return None, "请输入文本"
        if not ref_audio:
            return None, "请上传参考音频"
        if not ref_text:
            return None, "请输入参考音频文本"
        try:
            fn = load_tts("clone")
            path = fn(text, ref_audio, ref_text, language="zh")
            return path, f"已保存: {path}"
        except Exception as e:
            return None, f"错误: {e}"

    btn_gen.click(generate, [text, ref_audio, ref_text], [audio_out, status])


# ── 定制音色 Tab ──

SPEAKERS = [
    ("Serena", "温暖温柔的年轻女性声音（中文）"),
    ("Vivian", "明亮略带棱角的年轻女性声音（中文）"),
    ("Uncle_Fu", "成熟低沉柔和的男性声音（中文）"),
    ("Ryan", "富有节奏感的动态男声（英文）"),
    ("Aiden", "阳光美国男性声音（英文）"),
    ("Ono_Anna", "活泼的日语女性声音（日文）"),
    ("Sohee", "温暖感人的韩语女性声音（韩文）"),
    ("Eric", "活泼成都男性声音（四川方言）"),
    ("Dylan", "年轻北京男性声音（北京方言）"),
]


def _build_custom_tab():
    text = gr.Textbox(label="文本内容", lines=4, placeholder="输入要合成的文字...")
    voice = gr.Dropdown(
        choices=[(desc, key) for key, desc in SPEAKERS],
        value="Serena",
        label="音色",
    )
    instruct = gr.Textbox(
        label="语气指令（可选）",
        lines=2,
        placeholder="如：语速放慢，带感情",
    )
    btn_gen = gr.Button("生成并试听", variant="primary")
    audio_out = gr.Audio(label="结果", autoplay=True)
    status = gr.Textbox(label="状态", interactive=False)

    def generate(text, voice, instruct):
        if not text:
            return None, "请输入文本"
        try:
            fn = load_tts("custom")
            path = fn(text, voice=voice, instruct=instruct or None, language="zh")
            return path, f"已保存: {path}"
        except Exception as e:
            return None, f"错误: {e}"

    btn_gen.click(generate, [text, voice, instruct], [audio_out, status])


# ── 语音转文字 Tab ──

def _build_asr_tab():
    audio_input = gr.Audio(label="上传或录音", type="filepath")
    btn = gr.Button("转写", variant="primary")
    result = gr.Textbox(label="识别结果", lines=8)
    status = gr.Textbox(label="状态", interactive=False)

    def transcribe(audio_path):
        if not audio_path:
            return "", "请上传音频"
        try:
            fn = load_asr()
            text, lang = fn(audio_path, language="zh", quiet=True)
            return text, f"识别完成（语言: {lang}）"
        except Exception as e:
            return "", f"错误: {e}"

    btn.click(transcribe, audio_input, [result, status])


# ── 字幕生成 Tab ──

def _build_subtitle_tab():
    audio_input = gr.Audio(label="上传语音", type="filepath")
    text_input = gr.Textbox(label="语音文本", lines=6, placeholder="输入或粘贴语音对应的文本...")
    btn = gr.Button("生成字幕", variant="primary")
    file_out = gr.File(label="下载字幕")
    preview = gr.Textbox(label="预览", lines=8, interactive=False)
    status = gr.Textbox(label="状态", interactive=False)

    def generate(audio_path, text):
        if not audio_path:
            return None, "", "请上传音频"
        if not text:
            return None, "", "请输入文本"
        try:
            fn = load_aligner()
            path = fn(audio_path, text)
            content = Path(path).read_text(encoding="utf-8")
            return path, content, f"已保存: {path}"
        except Exception as e:
            return None, "", f"错误: {e}"

    btn.click(generate, [audio_input, text_input], [file_out, preview, status])


# ── 主界面 ──

def main():
    with gr.Blocks(title="MCP Tools") as demo:
        gr.Markdown("# MCP Tools")
        gr.Markdown("本地 MLX 语音工具集")

        with gr.Tabs():
            with gr.Tab("💬 对话"):
                _build_chat_tab()

            with gr.Tab("🔊 语音设计"):
                _build_design_tab()

            with gr.Tab("🎤 声音克隆"):
                _build_clone_tab()

            with gr.Tab("🗣️ 定制音色"):
                _build_custom_tab()

            with gr.Tab("📝 语音转文字"):
                _build_asr_tab()

            with gr.Tab("📺 字幕生成"):
                _build_subtitle_tab()

    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
