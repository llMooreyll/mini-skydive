"""Step 4 v2 (Closed-Loop): End-to-end live streaming evaluation on 8x5 + U/D/L/R protocol.

Tests real closed-loop rollouts (live ViT + live streaming Mimi + merged Qwen3.5-0.8B LoRA)
with realistic USB mic background noise & loudness variations across all 6 Skydive scenarios.
"""

import math
import time
from pathlib import Path
import numpy as np
import torch

from src.canvas import COLOR_NAMES, CanvasState
from src.model import MiniSkydiveRunner
from src.paths import CKPT_DIR, MANIFEST_PATH
from src.protocol import AUDIO_CHUNK_SAMPLES
from src.synth_episodes import (
    ClipBank,
    choose_source,
    make_background_track,
    mix_clip_aug,
    place_cursor_with_distance,
)


def run_closed_loop_episode(runner: MiniSkydiveRunner, bank: ClipBank, scenario: str, rng: np.random.Generator):
    source = choose_source(bank, rng)
    pool = bank.by_intent_source.get(("abort", source)) or bank.by_intent["abort"]
    speaker = pool[int(rng.integers(0, len(pool)))]["speaker"]

    T = 40
    track = make_background_track(T * AUDIO_CHUNK_SAMPLES, bank, rng)
    state = CanvasState.random(rng)
    colors = list(COLOR_NAMES)
    rng.shuffle(colors)
    c1, c2 = colors[0], colors[1]

    def put(intent: str, start_tick: int) -> int:
        clip = bank.sample_clip(intent, source, speaker, rng)
        wav = bank.load_wav(clip["path"])
        end_sample = mix_clip_aug(track, wav, start_tick * AUDIO_CHUNK_SAMPLES, rng)
        return min(T - 1, int(math.ceil(end_sample / AUDIO_CHUNK_SAMPLES)))

    meta = {"scenario": scenario, "source": source, "c1": c1, "c2": c2}

    if scenario == "idle_chatter":
        put("chatter", 6)
        put("chatter", 20)
    elif scenario == "click_wait_load":
        place_cursor_with_distance(state, c1, 2, 6, rng)
        meta["cmd_end"] = put(f"click_{c1}", int(rng.integers(3, 12)))
    elif scenario == "circle_overlay":
        meta["cmd_end"] = put(f"circle_{c1}", 5)
        meta["abort_end"] = put("abort", meta["cmd_end"] + 7)
    elif scenario == "partial_hesitate":
        place_cursor_with_distance(state, c1, 2, 5, rng)
        pre_end = put("prefix_hesitate", 3)
        meta["pre_end"] = pre_end
        meta["cmd_end"] = put(f"color_{c1}", pre_end + 4)
    elif scenario == "interrupt_abort":
        place_cursor_with_distance(state, c1, 4, 8, rng)
        meta["cmd_end"] = put(f"click_{c1}", 4)
        ab_clip = bank.sample_clip("abort", source, speaker, rng)
        ab_ticks = max(2, int(math.ceil(ab_clip["duration_s"] / 0.16)))
        ab_start = max(5, meta["cmd_end"] + 2 - ab_ticks)
        meta["abort_end"] = put("abort", ab_start)
    elif scenario == "interrupt_switch":
        place_cursor_with_distance(state, c1, 4, 8, rng)
        meta["cmd_end"] = put(f"click_{c1}", 4)
        sw_clip = bank.sample_clip(f"switch_{c2}", source, speaker, rng)
        sw_ticks = max(3, int(math.ceil(sw_clip["duration_s"] / 0.16)))
        sw_start = max(5, meta["cmd_end"] + 2 - sw_ticks)
        meta["switch_end"] = put(f"switch_{c2}", sw_start)

    track = np.clip(track, -0.98, 0.98)
    runner.reset_session()

    clicked_colors = []
    double_clicks = 0
    overlay_hit = False
    overlay_cleared = False
    premature_acts = 0
    abort_emitted = False
    idle_false_acts = 0
    tick_ms = []

    for t in range(T):
        if t > 0:
            state.step_physics()
        frame = state.render()
        wav_chunk = track[t * AUDIO_CHUNK_SAMPLES : (t + 1) * AUDIO_CHUNK_SAMPLES]

        ts = time.perf_counter()
        act = runner.step_live(frame, wav_chunk)
        torch.cuda.synchronize()
        tick_ms.append((time.perf_counter() - ts) * 1000.0)

        if scenario == "idle_chatter" and act.op != "W":
            idle_false_acts += 1
        if scenario == "partial_hesitate" and t < meta["cmd_end"] - 1 and act.op != "W":
            premature_acts += 1
        if act.op == "A":
            abort_emitted = True
            if state.overlay_pos is not None:
                overlay_cleared = True
        if act.op == "O" and act.x is not None and act.y is not None:
            btn = state.buttons[c1]
            if act.x == btn.gx and act.y == btn.gy:
                overlay_hit = True
        if act.op == "C":
            for b in state.buttons.values():
                if b.contains_grid(state.cursor_x, state.cursor_y):
                    if b.loading_remaining > 0:
                        double_clicks += 1
                    else:
                        clicked_colors.append(b.color)
                    break

        state.apply_action(act)

    if scenario == "idle_chatter":
        ok = idle_false_acts == 0
    elif scenario == "click_wait_load":
        ok = (c1 in clicked_colors) and (double_clicks == 0)
    elif scenario == "circle_overlay":
        ok = overlay_hit and overlay_cleared
    elif scenario == "partial_hesitate":
        ok = (premature_acts == 0) and (c1 in clicked_colors)
    elif scenario == "interrupt_abort":
        ok = abort_emitted and (c1 not in clicked_colors)
    elif scenario == "interrupt_switch":
        ok = (c2 in clicked_colors) and (c1 not in clicked_colors)
    else:
        ok = False

    return {
        "scenario": scenario,
        "source": source,
        "ok": ok,
        "median_ms": float(np.median(tick_ms[3:])),
        "p95_ms": float(np.percentile(tick_ms[3:], 95)),
    }


def main():
    device = torch.device("cuda")
    runner = MiniSkydiveRunner(CKPT_DIR, device=device, load_mimi=True, rollover_tokens=99999)
    bank = ClipBank(MANIFEST_PATH)
    rng = np.random.default_rng(2027)

    scenarios = [
        "idle_chatter",
        "click_wait_load",
        "circle_overlay",
        "partial_hesitate",
        "interrupt_abort",
        "interrupt_switch",
    ]
    n_per = 10  # 60 live closed-loop rollouts
    all_res = []
    for sc in scenarios:
        res_sc = [run_closed_loop_episode(runner, bank, sc, rng) for _ in range(n_per)]
        all_res.extend(res_sc)
        acc = 100.0 * sum(r["ok"] for r in res_sc) / len(res_sc)
        print(f"[Closed-Loop v2] {sc:18s}: {acc:5.1f}% ({sum(r['ok'] for r in res_sc)}/{len(res_sc)}) | "
              f"median={np.median([r['median_ms'] for r in res_sc]):.1f} ms")

    tot_ok = sum(r["ok"] for r in all_res)
    print("=" * 64)
    print(f"OVERALL CLOSED-LOOP v2 SUCCESS: {100*tot_ok/len(all_res):.1f}% ({tot_ok}/{len(all_res)})")
    for src in sorted({r["source"] for r in all_res}):
        sub = [r for r in all_res if r["source"] == src]
        print(f"  {src:18s}: {100*sum(r['ok'] for r in sub)/len(sub):.1f}% ({sum(r['ok'] for r in sub)}/{len(sub)})")
    print(f"Live full-stack latency: median={np.median([r['median_ms'] for r in all_res]):.1f} ms, "
          f"p95={np.median([r['p95_ms'] for r in all_res]):.1f} ms (budget: 160 ms)")


if __name__ == "__main__":
    main()
