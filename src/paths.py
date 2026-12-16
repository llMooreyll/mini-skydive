"""Centralized portable project paths for Mini-Skydive.

All paths resolve relative to the repository root by default and can be
overridden with environment variables when needed:
  - MINI_SKYDIVE_DATA_DIR
  - MINI_SKYDIVE_CKPT_DIR
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("MINI_SKYDIVE_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
AUDIO_CLIPS_DIR = DATA_ROOT / "audio_clips"
MANIFEST_PATH = AUDIO_CLIPS_DIR / "manifest.json"
REAL_NOISE_PATH = DATA_ROOT / "real_mic_noise.wav"
EPISODES_DIR = DATA_ROOT / "episodes_v2"
FEATURES_DIR = DATA_ROOT / "features_v2"
CKPT_DIR = Path(
    os.environ.get("MINI_SKYDIVE_CKPT_DIR", str(PROJECT_ROOT / "checkpoints/mini_skydive_v2"))
).expanduser()
ASSETS_DIR = PROJECT_ROOT / "assets"
