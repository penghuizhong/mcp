import os
import time
import json
import subprocess
import tempfile
from pathlib import Path
from urllib import request

import requests
import dashscope
from dashscope.audio.qwen_asr import QwenTranscription

# 🛠️ 务必替换为你最新生成的 API-KEY，保护账号安全
dashscope.api_key = "sk-1c6d971b67924e4389e99fd44ab1d3fe"
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'



# ========== 1. 上传文件到 DashScope 获取临时 URL ==========
def upload_file_to_dashscope(file_path: str) -> str:
    """
    上传本地文件到 DashScope，获取临时可访问的 OSS URL。
    """
    print(f"📤 正在上传文件到 DashScope 云端...")
    
    upload_url = f"{dashscope.base_http_api_url}/files"
    headers = {
        "Authorization": f"Bearer {dashscope.api_key}"
    }
    
    with open(file_path, "rb") as f:
        files = {
            "files": (os.path.basename(file_path), f, "application/octet-stream")
        }
        response = requests.post(upload_url, files=files, headers=headers, data={"purpose": "inference"})
    
    if response.status_code != 200:
        raise Exception(f"文件上传失败: {response.text}")
    
    data = response.json()
    if "data" in data and "uploaded_files" in data["data"]:
        file_id = data["data"]["uploaded_files"][0]["file_id"]
        print(f"✅ 文件上传成功 (ID: {file_id})，正在获取下载链接...")
        
        # 获取文件 URL
        file_info_url = f"{dashscope.base_http_api_url}/files/{file_id}"
        info_response = requests.get(file_info_url, headers=headers)
        
        if info_response.status_code == 200:
            file_info = info_response.json()
            file_url = file_info["data"]["url"]
            return file_url
        else:
            raise Exception(f"获取文件 URL 失败: {info_response.text}")
    else:
        raise Exception(f"上传响应格式异常: {data}")


# ========== 2. 音频预处理 (M1 Pro 高速转码 - 纯净 WAV 格式) ==========
def prepare_audio(input_file: str) -> str:
    print(f"🎧 正在调用 M1 Pro 算力极速提取纯净音频 (WAV标准格式)...")
    temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    
    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-ar", "16000",      # 强制 16kHz 采样率 (ASR 黄金标准)
        "-ac", "1",          # 强制单声道
        "-c:a", "pcm_s16le", # 使用最标准的无损 16-bit PCM 编码
        temp_audio
    ]
    
    # 隐藏 ffmpeg 冗长的输出
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return temp_audio


# ========== 3. 云端识别 (Qwen3-ASR 专属接口) ==========
def transcribe_cloud(audio_path: str) -> str:
    print("🚀 正在上传音频并唤醒 Qwen3-ASR 大模型...")
    
    # 先上传文件获取临时 URL
    file_url = upload_file_to_dashscope(audio_path)
    
    # 发起异步任务
    task_response = QwenTranscription.async_call(
        model='qwen3-asr-flash-filetrans',
        file_url=file_url,
        enable_itn=True
    )
    
    task_id = task_response.output.task_id
    print(f"⏳ 任务已提交 (ID: {task_id})，云端正在解析服装术语，请稍候...")
    
    # 自动轮询等待结果
    task_result = QwenTranscription.wait(task=task_id)

    if task_result.status_code == 200:
        out = task_result.output
        task_status = out.get('task_status', '')
        
        if task_status == 'SUCCEEDED':
            # 兼容 Qwen3 最新扁平化的 JSON 结构
            result_url = out.get('result', {}).get('transcription_url')
            if not result_url:
                result_url = out.get('transcription_url')
            if not result_url and 'results' in out and len(out['results']) > 0:
                result_url = out['results'][0].get('transcription_url')
                
            if not result_url:
                raise Exception(f"任务已成功，但找不到下载链接。完整数据: {out}")
            
            result_data = json.loads(request.urlopen(result_url).read().decode('utf8'))
            
            full_text = ""
            if 'transcripts' in result_data:
                full_text = "".join([t.get('text', '') for t in result_data['transcripts']])
            elif 'sentences' in result_data:
                full_text = "".join([s.get('text', '') for s in result_data['sentences']])
            elif 'text' in result_data:
                full_text = result_data['text']
            
        
                
            return full_text
            
        elif task_status == 'FAILED':
            # 如果云端拒绝，立刻把阿里云的底牌亮出来
            error_msg = out.get('message', '未知错误')
            error_code = out.get('code', '未知代码')
            raise Exception(f"\n❌ 云端任务失败！\n原因: {error_msg} (代码: {error_code})\n完整数据: {out}")
            
        else:
            raise Exception(f"未知任务状态: {task_status}")
    else:
        raise Exception(f"API调用报错: {task_result.message}")


# ========== 4. 保存结果 ==========
def save_final_md(text: str, original_name: str) -> Path:
    output_dir = Path("outputs/cloud_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    md_path = output_dir / f"{original_name}_精修版.md"
    content = f"# 【方圆智版 AI】视频转录稿\n\n> 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{text}"
    md_path.write_text(content, encoding="utf-8")
    return md_path


# ========== 主程序 ==========
def main():
    print("\n" + "="*45)
    print("👔 方圆智版 AI - 云端高精度转录系统 (Qwen3)")
    print("="*45)
    
    # 自动处理拖拽文件自带的引号和空格
    file_path = input("请输入视频或音频路径: ").strip().strip("'").strip('"')
    
    if not os.path.exists(file_path):
        print("❌ 路径无效，请检查文件是否存在！")
        return

    start_time = time.time()
    audio_temp = None
    
    try:
        # 第一步：转码
        audio_temp = prepare_audio(file_path)
        
        # 第二步：上云识别
        text = transcribe_cloud(audio_temp)
        
        # 第三步：生成 Markdown
        stem = Path(file_path).stem
        md_file = save_final_md(text, stem)
        
        print(f"\n✅ 转录完美成功！总耗时: {int(time.time() - start_time)} 秒")
        print(f"📄 终稿已生成在: {md_file}")
        
    except Exception as e:
        print(f"\n❌ 运行过程中出现错误: {e}")
        
    finally:
        # 无论成功失败，确保删除临时的 wav 文件，不占用 Mac 硬盘
        if audio_temp and os.path.exists(audio_temp):
            os.remove(audio_temp)


if __name__ == "__main__":
    main()
