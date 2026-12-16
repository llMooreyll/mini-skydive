"""Generate closed-vocabulary Chinese voice clips using edge-tts (multi-speaker + speed diversity).

Outputs 24 kHz mono WAV clips (silence-trimmed) and writes data/audio_clips/manifest.json.
"""

import asyncio
import io
import json
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import edge_tts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data/audio_clips"
EDGE_DIR = OUT_DIR / "edge"
SR = 24000

PHRASES = {
    "click_red": ["点红的", "点击红色", "点一下红的"],
    "click_blue": ["点蓝的", "点击蓝色", "点一下蓝的"],
    "click_green": ["点绿的", "点击绿色", "点一下绿的"],
    "click_yellow": ["点黄的", "点击黄色", "点一下黄的"],
    "circle_red": ["圈红的", "标一下红的"],
    "circle_blue": ["圈蓝的", "标一下蓝的"],
    "circle_green": ["圈绿的", "标一下绿的"],
    "circle_yellow": ["圈黄的", "标一下黄的"],
    "prefix_hesitate": ["帮我点一下那个", "去点那个", "帮我选一下那个"],
    "color_red": ["红的", "红色的"],
    "color_blue": ["蓝的", "蓝色的"],
    "color_green": ["绿的", "绿色的"],
    "color_yellow": ["黄的", "黄色的"],
    "abort": ["停", "停下", "算了", "别点了"],
    "switch_red": ["不对换红的", "换红的"],
    "switch_blue": ["不对换蓝的", "换蓝的"],
    "switch_green": ["不对换绿的", "换绿的"],
    "switch_yellow": ["不对换黄的", "换黄的"],
    "chatter": ["今天天气不错", "等一下我想想", "这个怎么弄来着", "先看看吧"],
}

VOICES = [
    ("zh-CN-YunxiNeural", "+0%"),
    ("zh-CN-YunxiNeural", "+15%"),
    ("zh-CN-YunjianNeural", "+0%"),
    ("zh-CN-YunjianNeural", "-10%"),
    ("zh-CN-YunyangNeural", "+5%"),
    ("zh-CN-XiaoxiaoNeural", "+0%"),
    ("zh-CN-XiaoxiaoNeural", "+15%"),
    ("zh-CN-XiaoyiNeural", "+0%"),
    ("zh-CN-liaoning-XiaobeiNeural", "+0%"),
    ("zh-TW-YunJheNeural", "+0%"),
]


def mp3_bytes_to_trimmed_wav(mp3_bytes: bytes) -> np.ndarray:
    """Decode MP3 bytes via ffmpeg to 24 kHz mono float32 and trim leading/trailing silence."""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-ar", str(SR), "-ac", "1", "-f", "f32le", "pipe:1",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=True,
    )
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    # Trim silence (< 0.015 amplitude) keeping 30ms margin
    active = np.where(np.abs(wav) > 0.015)[0]
    if len(active) > 0:
        margin = int(0.03 * SR)
        start = max(0, int(active[0]) - margin)
        end = min(len(wav), int(active[-1]) + margin)
        wav = wav[start:end]
    # Normalize peak to ~0.75
    peak = np.abs(wav).max() if len(wav) > 0 else 0.0
    if peak > 1e-4:
        wav = wav * (0.75 / peak)
    return wav


async def synth_one(sem: asyncio.Semaphore, intent: str, phrase_idx: int, text: str, voice_idx: int, voice: str, rate: str):
    out_wav = EDGE_DIR / f"{intent}__p{phrase_idx}__v{voice_idx}.wav"
    if out_wav.exists():
        info = sf.info(out_wav)
        return {
            "intent": intent,
            "text": text,
            "speaker": f"edge_{voice}_{rate}",
            "source": "edge",
            "path": str(out_wav),
            "duration_s": round(info.duration, 4),
        }
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                chunks = []
                async for msg in comm.stream():
                    if msg["type"] == "audio":
                        chunks.append(msg["data"])
                mp3_bytes = b"".join(chunks)
                wav = await asyncio.to_thread(mp3_bytes_to_trimmed_wav, mp3_bytes)
                sf.write(out_wav, wav, SR, subtype="PCM_16")
                return {
                    "intent": intent,
                    "text": text,
                    "speaker": f"edge_{voice}_{rate}",
                    "source": "edge",
                    "path": str(out_wav),
                    "duration_s": round(len(wav) / SR, 4),
                }
            except Exception as e:
                if attempt == 2:
                    print(f"[WARN] Failed {intent}/{text}/{voice}: {e}")
                    return None
                await asyncio.sleep(1.0 * (attempt + 1))


async def main():
    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(12)
    tasks = []
    for intent, phrases in PHRASES.items():
        for pi, text in enumerate(phrases):
            for vi, (voice, rate) in enumerate(VOICES):
                tasks.append(synth_one(sem, intent, pi, text, vi, voice, rate))

    print(f"Synthesizing {len(tasks)} edge-tts clips...")
    results = await asyncio.gather(*tasks)
    entries = [r for r in results if r is not None]

    # Merge with any existing non-edge entries (e.g. user cloned clips)
    manifest_path = OUT_DIR / "manifest.json"
    existing_other = []
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_other = [e for e in old if e.get("source") != "edge"]

    all_entries = entries + existing_other
    manifest_path.write_text(json.dumps(all_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done! Saved {len(entries)} edge-tts clips (+ {len(existing_other)} other) to {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
