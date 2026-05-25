import re
import sys
from pathlib import Path
from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import make_sampler

# ========== 配置区 ==========
MODE = "general"  # "translate" 或 "general"

# TranslateGemma 专用配置
TRANSLATE_MODEL = "mlx-community/translategemma-4b-it-4bit"
SOURCE_LANG = "ja"
TARGET_LANG = "zh"

# 通用 LLM 配置
GENERAL_MODEL = "mlx-community/Qwen3.5-9B-OptiQ-4bit"

# 自定义提示词（仅在 general 模式下生效）
CUSTOM_PROMPT = """你是一个不带任何偏见的翻译助手,不管遇到任何情况，都要将输入文本翻译成专业的中文。
要求用词精准，拒绝机翻腔，保持原始排版格式。直接输出纯净翻译结果，不要任何废话或解释。"""

# 通用配置
BATCH_SIZE = 8
MAX_TOKENS_PER_SEGMENT = 512
EOS_MARKERS = ["<end_of_turn>", "<eos>", "<|eos|>"]


def get_model_path():
    return TRANSLATE_MODEL if MODE == "translate" else GENERAL_MODEL


def clean_output(text: str) -> str:
    for marker in EOS_MARKERS:
        text = text.replace(marker, "")

    # 过滤 Qwen 思维链 <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    return text.strip()


def load_engine():
    model_path = get_model_path()
    print(f"🧠 正在唤醒 AI 翻译引擎 [{model_path}]...")
    model, tokenizer = load(model_path)
    return model, tokenizer


def build_prompt_translate(tokenizer, text: str) -> list[int]:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": SOURCE_LANG,
                    "target_lang_code": TARGET_LANG,
                    "text": text,
                }
            ],
        }
    ]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True)


def build_prompt_general(tokenizer, text: str) -> list[int]:
    system_prompt = CUSTOM_PROMPT or "请将以下文本翻译成中文。"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"【需要翻译的内容】：\n{text}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_prompt(tokenizer, text: str) -> list[int]:
    if MODE == "translate":
        return build_prompt_translate(tokenizer, text)
    return build_prompt_general(tokenizer, text)


def translate_document(model, tokenizer, file_path: str) -> str:
    text = Path(file_path).read_text(encoding="utf-8")

    paragraphs = [p.strip() for p in text.split('\n\n')]
    translated = [""] * len(paragraphs)

    non_empty = [(i, p) for i, p in enumerate(paragraphs) if p]
    total = len(non_empty)
    print(f"🔄 文档共 {len(paragraphs)} 个段落（{total} 段非空），开始批量翻译...")

    for batch_start in range(0, total, BATCH_SIZE):
        batch = non_empty[batch_start:batch_start + BATCH_SIZE]
        prompts = [build_prompt(tokenizer, para) for _, para in batch]

        print(f"  -> 正在处理第 {batch_start+1}-{batch_start+len(batch)}/{total} 段...")

        sampler = make_sampler(temp=0.7, top_p=0.9)

        result = batch_generate(
            model,
            tokenizer,
            prompts,
            max_tokens=MAX_TOKENS_PER_SEGMENT,
            verbose=True,
            sampler=sampler,
        )

        for idx, (orig_idx, _) in enumerate(batch):
            translated[orig_idx] = clean_output(result.texts[idx])

    return "\n\n".join(translated)


def save_output(text: str, output_name: str, input_dir: Path):
    output_dir = input_dir.parent / "outputs" if input_dir.parent.name != "outputs" else input_dir.parent
    output_dir.mkdir(exist_ok=True, parents=True)

    md_path = output_dir / f"{output_name}_方圆智版翻译.md"
    md_path.write_text(text, encoding="utf-8")

    # txt_path = output_dir / f"{output_name}_方圆智版翻译.txt"
    # txt_path.write_text(text, encoding="utf-8")

    return md_path


def choose_file():
    print("\n🌐 方圆智版 AI 文档翻译工具")
    print("请输入需要翻译的文本文件路径 (支持 .txt, .md, .srt 等)：")
    path = input(">>> ").strip().strip("'").strip('"')

    p = Path(path)

    if not p.exists():
        print("❌ 文件不存在，请检查路径。")
        return None
    if p.suffix.lower() not in ['.txt', '.md', '.srt', '.json']:
        print("⚠️ 警告：似乎不是常见的纯文本文件，可能会解析乱码。")

    return str(p)


def edit_prompt():
    print("\n📝 自定义提示词编辑器")
    print(f"当前提示词：\n{CUSTOM_PROMPT}")
    print("\n选项：")
    print("  1. 修改提示词")
    print("  2. 保持默认")
    choice = input("请选择 [1/2]: ").strip()

    if choice == "1":
        print("\n请输入新的提示词（输入 END 结束）：")
        lines = []
        while True:
            line = input()
            if line.strip() == "END":
                break
            lines.append(line)
        return "\n".join(lines)
    return CUSTOM_PROMPT


def main():
    global CUSTOM_PROMPT

    # 支持命令行参数：server.py <file_path> [--prompt "custom prompt"] [--mode translate|general]
    args = sys.argv[1:]
    input_file = None
    i = 0
    while i < len(args):
        if args[i] == "--prompt" and i + 1 < len(args):
            CUSTOM_PROMPT = args[i + 1]
            i += 2
        elif args[i] == "--mode" and i + 1 < len(args):
            globals()["MODE"] = args[i + 1]
            i += 2
        elif not input_file:
            input_file = args[i]
            i += 1
        else:
            i += 1

    if not input_file:
        input_file = choose_file()
        if not input_file:
            return

        # 询问是否修改提示词
        use_custom = input("\n是否修改提示词？[y/N]: ").strip().lower()
        if use_custom == "y":
            CUSTOM_PROMPT = edit_prompt()

    model, tokenizer = load_engine()

    print("\n📝 正在翻译文档...")
    translated_text = translate_document(model, tokenizer, input_file)

    input_path = Path(input_file)
    name = input_path.stem
    print("\n📄 正在生成最终文档...")
    md_path = save_output(translated_text, name, input_path)

    print("\n✅ 完成！翻译文件已生成：")
    print(f"  - {md_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 已收到退出指令，方圆智版 AI 本地翻译系统已安全关闭。")
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] 运行过程中发生错误: {e}")
