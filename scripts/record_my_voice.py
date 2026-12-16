"""Quick ~40-second real-microphone voice command recorder using PipeWire (pw-record --raw).

Records 2 takes of each core command directly from your actual USB microphone
so AudioProjector adapts natively to your real mic acoustics + room noise.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data/audio_clips"
REAL_DIR = OUT_DIR / "user_real_mic"
MANIFEST_PATH = OUT_DIR / "manifest.json"
SR = 24000

RECORD_ITEMS = [
    ("click_red", "点红的"),
    ("click_blue", "点蓝的"),
    ("click_green", "点绿的"),
    ("click_yellow", "点黄的"),
    ("circle_red", "圈红的"),
    ("circle_blue", "圈蓝的"),
    ("circle_green", "圈绿的"),
    ("circle_yellow", "圈黄的"),
    ("prefix_hesitate", "帮我点一下那个"),
    ("color_red", "红的"),
    ("color_blue", "蓝的"),
    ("color_green", "绿的"),
    ("color_yellow", "黄的"),
    ("abort", "停"),
    ("abort", "算了"),
    ("switch_red", "不对换红的"),
    ("switch_blue", "不对换蓝的"),
    ("switch_green", "不对换绿的"),
    ("switch_yellow", "不对换黄的"),
    ("chatter", "今天天气不错"),
]


def record_seconds(duration_s: float) -> np.ndarray:
    n_samples = int(SR * duration_s)
    n_bytes = n_samples * 4
    proc = subprocess.Popen(
        ["pw-record", "--raw", "--format=f32", f"--rate={SR}", "--channels=1", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    buf = bytearray()
    try:
        while len(buf) < n_bytes:
            chunk = proc.stdout.read(n_bytes - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
    finally:
        proc.terminate()
    wav = np.frombuffer(bytes(buf[:n_bytes]), dtype=np.float32).copy()
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    wav = wav - float(np.mean(wav))
    return wav


def trim_and_save(wav: np.ndarray, out_path: Path) -> float:
    peak = float(np.abs(wav).max())
    thresh = max(0.008, peak * 0.12)
    active = np.where(np.abs(wav) > thresh)[0]
    if len(active) > 0:
        margin = int(0.05 * SR)
        start = max(0, int(active[0]) - margin)
        end = min(len(wav), int(active[-1]) + margin)
        wav = wav[start:end]
    # Keep natural waveform shape, mild peak normalization to ~0.65 (aug scales it during training)
    peak = float(np.abs(wav).max())
    if peak > 1e-4:
        wav = wav * (0.65 / peak)
    sf.write(out_path, wav, SR, subtype="PCM_16")
    return len(wav) / SR


def main():
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("真实麦克风口令录制（共 20 条，每条 1.8 秒，总计约 45 秒）")
    print("先自动录 3 秒环境底噪，请保持安静...")
    print("=" * 60)
    noise = record_seconds(3.0)
    sf.write(OUT_DIR.parent / "real_mic_noise.wav", noise, SR, subtype="PCM_16")
    print(f"底噪录制完成 (rms={np.sqrt(np.mean(noise**2)):.5f})。\n")

    entries = []
    takes = 2
    for take in range(takes):
        print(f"\n--- 第 {take + 1}/{takes} 遍（按回车开始录下一条，尽量用平时说话的正常语速）---")
        for idx, (intent, text) in enumerate(RECORD_ITEMS):
            out_wav = REAL_DIR / f"{intent}__r{idx}__t{take}.wav"
            input(f"[{take+1}/{takes} | {idx+1:02d}/{len(RECORD_ITEMS)}] 准备读「{text}」，按回车立刻开始录 1.8 秒...")
            print(f"  >>> 正在录音：请读「{text}」...", flush=True)
            wav = record_seconds(1.8)
            rms = float(np.sqrt(np.mean(wav * wav)))
            dur = trim_and_save(wav, out_wav)
            print(f"  OK! raw_rms={rms:.4f}, trimmed_dur={dur:.2f}s -> {out_wav.name}")
            entries.append({
                "intent": intent,
                "text": text,
                "speaker": "user_real_mic",
                "source": "user_real_mic",
                "path": str(out_wav),
                "duration_s": round(dur, 4),
            })

    existing = []
    if MANIFEST_PATH.exists():
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        existing = [e for e in old if e.get("source") != "user_real_mic"]
    MANIFEST_PATH.write_text(
        json.dumps(existing + entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n全部录制完成！已写入 {len(entries)} 条真实麦克风口令到 {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
