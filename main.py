from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import subprocess
import os
import uuid
import re
import json
import base64
import shutil
import requests
from youtube_transcript_api import YouTubeTranscriptApi

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")


class AnalyzeRequest(BaseModel):
    youtube_url: str
    num_shorts: int = 5


class GenerateRequest(BaseModel):
    youtube_url: str
    start_time: int
    end_time: int
    title: str
    add_music: bool = True
    add_captions: bool = True


def extract_video_id(url: str):
    patterns = [
        r'(?:v=)([0-9A-Za-z_-]{11})',
        r'(?:youtu\.be\/)([0-9A-Za-z_-]{11})',
        r'(?:shorts\/)([0-9A-Za-z_-]{11})',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


@app.get("/health")
async def health():
    return {"status": "running", "message": "ClipGenius backend is live!"}


@app.post("/analyze")
async def analyze_video(request: AnalyzeRequest):
    video_id = extract_video_id(request.youtube_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL.")

    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not get transcript. The video needs captions enabled. ({str(e)[:120]})",
        )

    formatted = ""
    for item in transcript_list[:400]:
        m = int(item['start'] // 60)
        s = int(item['start'] % 60)
        formatted += f"[{m}:{s:02d}] {item['text']}\n"

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    prompt = f"""You are a viral short-form video expert for TikTok, YouTube Shorts and Reels.

Analyze this transcript and identify the {request.num_shorts} BEST moments to clip into viral shorts (each 30-90 seconds).

Pick moments with: a strong hook in the first 3 seconds, a surprising fact / emotional moment / actionable tip, natural start and end points, high rewatch potential.

Transcript with timestamps:
{formatted}

Return ONLY valid JSON, no markdown, no other text:
{{
  "shorts": [
    {{
      "title": "Punchy title under 60 characters",
      "start_time": 45,
      "end_time": 110,
      "hook": "First sentence that grabs attention",
      "why_viral": "One sentence why this performs",
      "emotion": "curiosity"
    }}
  ]
}}
start_time / end_time must be integers in SECONDS. Each short 30-90 seconds long."""

    message = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text.strip()
    try:
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        shorts_data = json.loads(json_match.group())
    except Exception:
        raise HTTPException(status_code=500, detail="AI returned an unexpected response. Try again.")

    return {
        "video_id": video_id,
        "shorts": shorts_data.get("shorts", []),
        "total_found": len(shorts_data.get("shorts", [])),
    }


@app.post("/generate-short")
async def generate_short(request: GenerateRequest):
    video_id = extract_video_id(request.youtube_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    job_id = str(uuid.uuid4())[:8]
    work_dir = f"/tmp/{job_id}"
    os.makedirs(work_dir, exist_ok=True)

    full_video = f"{work_dir}/full.mp4"
    clip_raw = f"{work_dir}/clip_raw.mp4"
    clip_vertical = f"{work_dir}/clip_vertical.mp4"
    clip_captioned = f"{work_dir}/clip_captioned.mp4"
    clip_final = f"{work_dir}/clip_final.mp4"
    srt_file = f"{work_dir}/captions.srt"

    try:
        import yt_dlp
        ydl_opts = {
            'format': 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best',
            'outtmpl': full_video,
            'merge_output_format': 'mp4',
            'quiet': True,
            'no_warnings': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([request.youtube_url])

        if not os.path.exists(full_video):
            raise HTTPException(status_code=500, detail="Failed to download video")

        duration = request.end_time - request.start_time

        subprocess.run([
            'ffmpeg', '-ss', str(request.start_time), '-i', full_video,
            '-t', str(duration),
            '-c:v', 'libx264', '-c:a', 'aac',
            '-avoid_negative_ts', 'make_zero',
            clip_raw, '-y', '-loglevel', 'error',
        ], check=True)

        subprocess.run([
            'ffmpeg', '-i', clip_raw,
            '-vf', 'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1',
            '-c:v', 'libx264', '-preset', 'fast',
            '-c:a', 'aac', '-b:a', '128k',
            clip_vertical, '-y', '-loglevel', 'error',
        ], check=True)

        current_clip = clip_vertical

        if request.add_captions and OPENAI_API_KEY:
            try:
                with open(clip_raw, 'rb') as audio_file:
                    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
                    files = {
                        "file": ("clip.mp4", audio_file, "video/mp4"),
                        "model": (None, "whisper-1"),
                        "response_format": (None, "srt"),
                    }
                    resp = requests.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        headers=headers, files=files, timeout=120,
                    )
                if resp.status_code == 200:
                    with open(srt_file, 'w') as f:
                        f.write(resp.text)
                    subprocess.run([
                        'ffmpeg', '-i', clip_vertical,
                        '-vf', (
                            f"subtitles='{srt_file}':force_style="
                            "'FontName=Arial,FontSize=18,Bold=1,"
                            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                            "BackColour=&H80000000,Outline=2,Shadow=1,"
                            "Alignment=2,MarginV=60'"
                        ),
                        '-c:v', 'libx264', '-preset', 'fast', '-c:a', 'copy',
                        clip_captioned, '-y', '-loglevel', 'error',
                    ], check=True)
                    current_clip = clip_captioned
            except Exception:
                pass

        if request.add_music:
            bg_music = f"{work_dir}/bg.mp3"
            subprocess.run([
                'ffmpeg', '-f', 'lavfi',
                '-i', f'anoisesrc=color=pink:amplitude=0.03:duration={duration}',
                '-af', 'lowpass=f=800,volume=0.08',
                bg_music, '-y', '-loglevel', 'error',
            ])
            if os.path.exists(bg_music):
                subprocess.run([
                    'ffmpeg', '-i', current_clip, '-i', bg_music,
                    '-filter_complex',
                    '[0:a]volume=1.0[main];[1:a]volume=0.12[bg];[main][bg]amix=inputs=2:duration=first[aout]',
                    '-map', '0:v', '-map', '[aout]',
                    '-c:v', 'copy', '-c:a', 'aac',
                    clip_final, '-y', '-loglevel', 'error',
                ], check=True)
                current_clip = clip_final

        with open(current_clip, 'rb') as f:
            video_bytes = f.read()

        video_b64 = base64.b64encode(video_bytes).decode('utf-8')
        safe_title = re.sub(r'[^a-zA-Z0-9_-]', '_', request.title)[:50]

        return {
            "success": True,
            "video_base64": video_b64,
            "filename": f"{safe_title}_short.mp4",
            "duration": duration,
            "file_size_mb": round(len(video_bytes) / 1024 / 1024, 1),
        }

    except subprocess.CalledProcessError:
        raise HTTPException(status_code=500, detail="Video processing failed (FFmpeg error)")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)[:150]}")
    finally:
        try:
            shutil.rmtree(work_dir)
        except Exception:
            pass
