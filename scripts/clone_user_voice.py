"""Optional voice-cloning augmentation script using a local GPT-SoVITS installation.

Example usage:
  /path/to/GPT-SoVITS/.venv/bin/python scripts/clone_user_voice.py \
      --gsv-root /path/to/GPT-SoVITS \
      --ref-wav data/user_ref_clip.wav \
      --ref-text "Transcript of your 5-second reference audio clip."
"""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "data/audio_clips"
USER_DIR = OUT_DIR / "user_clone"
TARGET_SR = 24000


def _sf_load(uri, *args, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


torchaudio.load = _sf_load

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

VARIANTS = [
    (0.95, 101),
    (1.05, 202),
    (1.18, 303),
]


def postprocess(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != TARGET_SR:
        g = int(np.gcd(sr, TARGET_SR))
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    active = np.where(np.abs(wav) > 0.015)[0]
    if len(active) > 0:
        margin = int(0.03 * TARGET_SR)
        start = max(0, int(active[0]) - margin)
        end = min(len(wav), int(active[-1]) + margin)
        wav = wav[start:end]
    peak = float(np.abs(wav).max()) if len(wav) > 0 else 0.0
    if peak > 1e-4:
        wav = wav * (0.75 / peak)
    return wav


def main():
    parser = argparse.ArgumentParser(description="Clone closed-vocabulary commands using local GPT-SoVITS.")
    parser.add_argument("--gsv-root", type=Path, required=True, help="Path to local GPT-SoVITS repository")
    parser.add_argument("--ref-wav", type=Path, required=True, help="Path to reference voice WAV clip")
    parser.add_argument("--ref-text", type=str, required=True, help="Transcript of reference voice clip")
    parser.add_argument("--lang", type=str, default="zh", help="Language code for GPT-SoVITS (default: zh)")
    args = parser.parse_args()

    gsv_root = args.gsv_root.resolve()
    ref_wav = str(args.ref_wav.resolve())

    sys.path.insert(0, str(gsv_root))
    sys.path.insert(0, str(gsv_root / "GPT_SoVITS"))
    os.chdir(str(gsv_root))

    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    USER_DIR.mkdir(parents=True, exist_ok=True)
    cfg = TTS_Config(str(gsv_root / "GPT_SoVITS/configs/tts_infer.yaml"))
    tts = TTS(cfg)

    entries = []
    total = sum(len(v) for v in PHRASES.values()) * len(VARIANTS)
    done = 0
    for intent, phrases in PHRASES.items():
        for pi, text in enumerate(phrases):
            for vi, (speed, seed) in enumerate(VARIANTS):
                out_wav = USER_DIR / f"{intent}__p{pi}__u{vi}.wav"
                if not out_wav.exists():
                    gen = tts.run({
                        "text": text + "。",
                        "text_lang": args.lang,
                        "ref_audio_path": ref_wav,
                        "prompt_text": args.ref_text,
                        "prompt_lang": args.lang,
                        "top_k": 12,
                        "top_p": 0.9,
                        "temperature": 0.9,
                        "text_split_method": "cut0",
                        "batch_size": 1,
                        "speed_factor": speed,
                        "seed": seed,
                        "parallel_infer": True,
                        "repetition_penalty": 1.35,
                    })
                    sr, audio = next(gen)
                    wav = postprocess(audio, sr)
                    sf.write(out_wav, wav, TARGET_SR, subtype="PCM_16")
                    dur = len(wav) / TARGET_SR
                else:
                    dur = sf.info(out_wav).duration
                entries.append({
                    "intent": intent,
                    "text": text,
                    "speaker": f"user_clone_s{speed}",
                    "source": "user_clone",
                    "path": str(out_wav),
                    "duration_s": round(dur, 4),
                })
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"Cloned {done}/{total} user-voice clips...")

    manifest_path = OUT_DIR / "manifest.json"
    existing_other = []
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_other = [e for e in old if e.get("source") != "user_clone"]
    manifest_path.write_text(
        json.dumps(existing_other + entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done! Saved {len(entries)} user-cloned clips (+ {len(existing_other)} other) to {manifest_path}")


if __name__ == "__main__":
    main()
