"""Synthetic streaming episode generator v2 for Mini-Skydive (Route B):
- 8x5 ViT-patch-aligned grid + deterministic 1-token U/D/L/R movement -> C -> loading wait
- Real USB microphone ambient noise + wide acoustic augmentation (loudness, bandpass EQ, light reverb)
- Supports user_real_mic (if recorded), user_clone (GPT-SoVITS), and edge-tts sources
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

from src.canvas import COLOR_NAMES, CanvasState
from src.protocol import (
    ABORT,
    AUDIO_CHUNK_SAMPLES,
    AUDIO_SR,
    CLICK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    WAIT,
    Action,
    overlay,
)

from src.paths import DATA_ROOT, EPISODES_DIR, MANIFEST_PATH, REAL_NOISE_PATH

SCENARIOS = [
    ("idle_chatter", 0.12),
    ("click_wait_load", 0.24),
    ("circle_overlay", 0.16),
    ("partial_hesitate", 0.16),
    ("interrupt_abort", 0.16),
    ("interrupt_switch", 0.16),
]


class ClipBank:
    def __init__(self, manifest_path: Path):
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.by_intent_source: Dict[Tuple[str, str], List[dict]] = {}
        self.by_intent: Dict[str, List[dict]] = {}
        self.wav_cache: Dict[str, np.ndarray] = {}
        self.sources = sorted({e["source"] for e in entries})
        for e in entries:
            self.by_intent.setdefault(e["intent"], []).append(e)
            self.by_intent_source.setdefault((e["intent"], e["source"]), []).append(e)
        self.real_noise = None
        if REAL_NOISE_PATH.exists():
            rn, sr = sf.read(REAL_NOISE_PATH, dtype="float32")
            if rn.ndim > 1:
                rn = rn.mean(axis=-1)
            self.real_noise = rn
        print(f"Loaded ClipBank: {len(entries)} clips across sources={self.sources}, "
              f"real_noise={'yes' if self.real_noise is not None else 'no'}")

    def load_wav(self, path: str) -> np.ndarray:
        if path not in self.wav_cache:
            wav, sr = sf.read(path, dtype="float32")
            assert sr == AUDIO_SR, f"Expected {AUDIO_SR}Hz, got {sr}Hz in {path}"
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            self.wav_cache[path] = wav
        return self.wav_cache[path]

    def sample_clip(self, intent: str, source: str, speaker: Optional[str], rng: np.random.Generator) -> dict:
        pool = self.by_intent_source.get((intent, source)) or self.by_intent[intent]
        if speaker is not None:
            same_spk = [e for e in pool if e["speaker"] == speaker]
            if same_spk:
                pool = same_spk
        return pool[int(rng.integers(0, len(pool)))]


def augment_speech_clip(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic USB microphone & room acoustic augmentation so AudioProjector generalizes live."""
    x = wav.astype(np.float32).copy()

    # 1) Random bandpass EQ simulating USB mic / headset / laptop mic frequency response (60% prob)
    if rng.random() < 0.65 and len(x) > 128:
        lo = float(rng.uniform(70.0, 260.0)) / (AUDIO_SR * 0.5)
        hi = float(rng.uniform(3400.0, 8500.0)) / (AUDIO_SR * 0.5)
        b, a = butter(2, [lo, min(0.95, hi)], btype="band")
        x = lfilter(b, a, x).astype(np.float32)

    # 2) Light room reverb (2-tap early reflection, 50% prob)
    if rng.random() < 0.50:
        d1 = int(rng.uniform(0.012, 0.035) * AUDIO_SR)
        d2 = int(rng.uniform(0.036, 0.065) * AUDIO_SR)
        g1 = float(rng.uniform(0.08, 0.22))
        g2 = float(rng.uniform(0.04, 0.14))
        rev = x.copy()
        if d1 < len(x):
            rev[d1:] += g1 * x[:-d1]
        if d2 < len(x):
            rev[d2:] += g2 * x[:-d2]
        x = rev

    # 3) Wide RMS loudness normalization covering BOTH quiet real USB mic (~0.025) & loud speech (~0.18)
    cur_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    if cur_rms > 1e-5:
        target_rms = float(np.exp(rng.uniform(math.log(0.025), math.log(0.18))))
        x = x * (target_rms / cur_rms)

    return np.clip(x, -0.95, 0.95)


def make_background_track(n_samples: int, bank: ClipBank, rng: np.random.Generator) -> np.ndarray:
    """Create realistic room floor noise using actual captured USB mic noise when available."""
    if bank.real_noise is not None and len(bank.real_noise) > 1024 and rng.random() < 0.80:
        rn = bank.real_noise
        reps = int(math.ceil(n_samples / len(rn))) + 1
        tiled = np.tile(rn, reps)
        start = int(rng.integers(0, len(rn)))
        bg = tiled[start : start + n_samples].copy()
        scale = float(rng.uniform(0.3, 1.8))
        bg = bg * scale
    else:
        rms = float(rng.uniform(0.001, 0.015))
        bg = rng.normal(0.0, rms, size=n_samples).astype(np.float32)
    return bg


def mix_clip_aug(track: np.ndarray, wav: np.ndarray, start_sample: int, rng: np.random.Generator) -> int:
    aug = augment_speech_clip(wav, rng)
    end_sample = min(len(track), start_sample + len(aug))
    n = end_sample - start_sample
    if n > 0:
        track[start_sample:end_sample] += aug[:n]
    return start_sample + len(aug)


def place_cursor_with_distance(state: CanvasState, target_color: str, min_dist: int, max_dist: int, rng: np.random.Generator):
    btn = state.buttons[target_color]
    cands = [
        (x, y)
        for x in range(8)
        for y in range(5)
        if min_dist <= (abs(x - btn.gx) + abs(y - btn.gy)) <= max_dist
    ]
    if cands:
        cx, cy = cands[int(rng.integers(0, len(cands)))]
        state.cursor_x, state.cursor_y = cx, cy


def step_1cell_deterministic(cx: int, cy: int, tx: int, ty: int) -> Action:
    """Deterministic Manhattan step: align X first (L/R), then Y (U/D), then C."""
    if cx < tx:
        return RIGHT
    if cx > tx:
        return LEFT
    if cy < ty:
        return DOWN
    if cy > ty:
        return UP
    return CLICK


def choose_source(bank: ClipBank, rng: np.random.Generator) -> str:
    has_real = "user_real_mic" in bank.sources
    has_clone = "user_clone" in bank.sources
    if has_real and has_clone:
        r = rng.random()
        if r < 0.40:
            return "user_real_mic"
        elif r < 0.70:
            return "user_clone"
        return "edge"
    if has_real:
        return "user_real_mic" if rng.random() < 0.55 else "edge"
    if has_clone:
        return "user_clone" if rng.random() < 0.50 else "edge"
    return bank.sources[0]


def generate_episode(bank: ClipBank, rng: np.random.Generator, force_scenario: Optional[str] = None, force_source: Optional[str] = None) -> dict:
    if force_scenario is None:
        names = [s[0] for s in SCENARIOS]
        probs = [s[1] for s in SCENARIOS]
        scenario = str(rng.choice(names, p=probs))
    else:
        scenario = force_scenario

    source = force_source if force_source is not None else choose_source(bank, rng)
    sample_pool = bank.by_intent_source.get(("abort", source)) or bank.by_intent["abort"]
    speaker = sample_pool[int(rng.integers(0, len(sample_pool)))]["speaker"]

    T = int(rng.integers(32, 42))  # 32..41 ticks = 5.1..6.6s (compact, dense interaction!)
    track = make_background_track(T * AUDIO_CHUNK_SAMPLES, bank, rng)
    state = CanvasState.random(rng)

    events: List[Tuple[int, str, Optional[str]]] = []
    audio_log = []

    def schedule_clip(intent: str, start_tick: int, jitter: bool = True) -> int:
        clip = bank.sample_clip(intent, source, speaker, rng)
        wav = bank.load_wav(clip["path"])
        offset = int(rng.integers(0, AUDIO_CHUNK_SAMPLES // 2)) if jitter else 0
        start_sample = start_tick * AUDIO_CHUNK_SAMPLES + offset
        end_sample = mix_clip_aug(track, wav, start_sample, rng)
        end_tick = min(T - 1, int(math.ceil(end_sample / AUDIO_CHUNK_SAMPLES)))
        audio_log.append({
            "intent": intent,
            "text": clip["text"],
            "source": clip["source"],
            "start_tick": start_tick,
            "end_tick": end_tick,
        })
        return end_tick

    colors = list(COLOR_NAMES)
    rng.shuffle(colors)
    c1, c2 = colors[0], colors[1]

    if scenario == "idle_chatter":
        n_chat = int(rng.integers(0, 3))
        cur_t = int(rng.integers(3, 12))
        for _ in range(n_chat):
            if cur_t < T - 8:
                et = schedule_clip("chatter", cur_t)
                cur_t = et + int(rng.integers(5, 12))

    elif scenario == "click_wait_load":
        place_cursor_with_distance(state, c1, min_dist=2, max_dist=7, rng=rng)
        # Broad start_tick (2..15) so model learns commands after both short and long silence
        t0 = int(rng.integers(2, 15))
        et1 = schedule_clip(f"click_{c1}", t0)
        events.append((et1, "click", c1))

    elif scenario == "circle_overlay":
        t0 = int(rng.integers(2, 12))
        et1 = schedule_clip(f"circle_{c1}", t0)
        events.append((et1, "circle", c1))
        t2 = et1 + int(rng.integers(4, 9))
        if t2 < T - 8:
            if rng.random() < 0.65:
                et2 = schedule_clip("abort", t2)
                events.append((et2, "abort", None))
            else:
                et2 = schedule_clip(f"click_{c2}", t2)
                events.append((et2, "click", c2))

    elif scenario == "partial_hesitate":
        place_cursor_with_distance(state, c1, min_dist=2, max_dist=6, rng=rng)
        t0 = int(rng.integers(2, 6))
        et_pre = schedule_clip("prefix_hesitate", t0)
        pause = int(rng.integers(3, 7))
        t_col = et_pre + pause
        if t_col < T - 10:
            et_col = schedule_clip(f"color_{c1}", t_col)
            events.append((et_col, "click", c1))

    elif scenario == "interrupt_abort":
        place_cursor_with_distance(state, c1, min_dist=4, max_dist=9, rng=rng)
        t0 = int(rng.integers(2, 7))
        et1 = schedule_clip(f"click_{c1}", t0)
        events.append((et1, "click", c1))
        ab_clip = bank.sample_clip("abort", source, speaker, rng)
        ab_ticks = max(2, int(math.ceil(ab_clip["duration_s"] / 0.16)))
        desired_end = et1 + int(rng.integers(2, 4))
        ab_start = max(t0 + 1, desired_end - ab_ticks)
        et_ab = max(et1 + 1, schedule_clip("abort", ab_start, jitter=False))
        events.append((et_ab, "abort", None))

    elif scenario == "interrupt_switch":
        place_cursor_with_distance(state, c1, min_dist=4, max_dist=9, rng=rng)
        t0 = int(rng.integers(2, 6))
        et1 = schedule_clip(f"click_{c1}", t0)
        events.append((et1, "click", c1))
        sw_clip = bank.sample_clip(f"switch_{c2}", source, speaker, rng)
        sw_ticks = max(3, int(math.ceil(sw_clip["duration_s"] / 0.16)))
        desired_end = et1 + int(rng.integers(2, 4))
        sw_start = max(t0 + 1, desired_end - sw_ticks)
        et_sw = max(et1 + 1, schedule_clip(f"switch_{c2}", sw_start, jitter=False))
        events.append((et_sw, "click", c2))

    track = np.clip(track, -0.98, 0.98)
    events.sort(key=lambda x: x[0])

    frames: List[np.ndarray] = []
    actions: List[Action] = []
    active_goal: Optional[Tuple[str, str]] = None
    ev_idx = 0

    for t in range(T):
        if t > 0:
            state.step_physics()
        frames.append(np.asarray(state.render(), dtype=np.uint8))

        aborted_now = False
        while ev_idx < len(events) and events[ev_idx][0] <= t:
            _, kind, col = events[ev_idx]
            ev_idx += 1
            if kind == "abort":
                active_goal = None
                aborted_now = True
            elif kind in ("click", "circle") and col is not None:
                active_goal = (kind, col)

        if aborted_now:
            act = ABORT
        elif active_goal is not None:
            gkind, gcol = active_goal
            btn = state.buttons[gcol]
            if gkind == "circle":
                act = overlay(btn.gx, btn.gy)
                active_goal = None
            elif gkind == "click":
                if btn.loading_remaining > 0:
                    act = WAIT
                else:
                    act = step_1cell_deterministic(state.cursor_x, state.cursor_y, btn.gx, btn.gy)
                    if act.op == "C":
                        active_goal = None
        else:
            act = WAIT

        actions.append(act)
        state.apply_action(act)

    return {
        "scenario": scenario,
        "source": source,
        "speaker": speaker,
        "T": T,
        "frames": np.stack(frames, axis=0),
        "wav": track,
        "actions": [(a.op, a.x, a.y) for a in actions],
        "events": events,
        "audio_log": audio_log,
    }


def main():
    import argparse
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=1200)
    parser.add_argument("--n_val", type=int, default=100)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    bank = ClipBank(MANIFEST_PATH)
    rng = np.random.default_rng(args.seed)

    for split, n in [("train", args.n_train), ("val", args.n_val)]:
        split_dir = EPISODES_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale files if regenerating
        for old_f in split_dir.glob("ep_*.pt"):
            old_f.unlink()
        counts = {}
        act_counts = {}
        src_counts = {}
        for i in range(n):
            ep = generate_episode(bank, rng)
            counts[ep["scenario"]] = counts.get(ep["scenario"], 0) + 1
            src_counts[ep["source"]] = src_counts.get(ep["source"], 0) + 1
            for op, _, _ in ep["actions"]:
                act_counts[op] = act_counts.get(op, 0) + 1
            torch.save(ep, split_dir / f"ep_{i:04d}.pt")
            if (i + 1) % 200 == 0 or (i + 1) == n:
                print(f"[{split}] Generated {i + 1}/{n} episodes...")
        print(f"[{split}] Scenarios: {counts}")
        print(f"[{split}] Sources  : {src_counts}")
        print(f"[{split}] Actions  : {act_counts}")


if __name__ == "__main__":
    main()
