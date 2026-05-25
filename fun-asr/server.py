import subprocess
import tempfile
from pathlib import Path
import json

# 引入阿里 FunASR 和后续处理工具
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

# ========== 1. 音频转换 ==========
def convert_audio(input_file: str) -> str:
    temp_wav = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ).name

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_file,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        temp_wav,
    ]

    subprocess.run(cmd, check=True)
    return temp_wav

# ========== 2. 转录 (阿里 FunASR 方案) ==========
def transcribe(audio_path: str) -> str:
    print("⏳ 正在加载阿里千问 SenseVoice 模型 (首次运行会自动下载)...")
    
    # 核心：引入 SenseVoice 模型和 FSMN-VAD 切音模型
    model = AutoModel(
        model="iic/SenseVoiceSmall",
        # trust_remote_code=True,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000}, # 智能切分长音频
        device="mps" # M1 Pro 跑 CPU 足以拉满速度
    )
    
    res = model.generate(
        input=audio_path,
        # language="en",
        use_itn=True,  # 强制开启标点符号与中文数字规范化
        batch_size_s=120,
        merge_vad=True
    )
    
    # 模型原输出会带有很多情绪标签（如 <|Happy|>、<|Speech|>），这里统一清理掉，只要纯净文本
    clean_text = rich_transcription_postprocess(res[0]["text"])
    return clean_text

# ========== 3. 输出文档 ==========
def save_output(text: str, output_name: str):
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # # txt
    # txt_path = output_dir / f"{output_name}.txt"
    # txt_path.write_text(text, encoding="utf-8")

    # md
    md_path = output_dir / f"{output_name}.md"
    md_path.write_text(f"# 转录结果\n\n{text}", encoding="utf-8")

    # # json
    # json_path = output_dir / f"{output_name}.json"
    # json_path.write_text(
    #     json.dumps({"text": text}, ensure_ascii=False, indent=2),
    #     encoding="utf-8"
    # )

    return md_path

# ========== 4. 交互选择文件 ==========
def choose_file():
    print("\n🎧 语音转文字工具 (FunASR 纯净中文版)")
    print("请输入音视频文件路径：")
    path = input(">>> ").strip().strip("'").strip('"')

    p = Path(path)

    if not p.exists():
        print("❌ 文件不存在")
        return None

    return str(p)

# ========== 5. 主流程 ==========
def main():
    input_file = choose_file()
    if not input_file:
        return

    print("\n🎧 正在转换音频...")
    wav = convert_audio(input_file)

    print("🧠 正在识别语音...")
    text = transcribe(wav)

    name = Path(input_file).stem

    print("📄 正在生成文档...")
    md = save_output(text, name)

    print("\n✅ 完成！文件已生成：")
    print(md)


if __name__ == "__main__":
    main()