"""Step 4: Offline streaming evaluation using MiniSkydiveRunner (real stateful KV/DeltaNet cache,
no teacher forcing) across all 6 Skydive behavioral scenarios.
"""

import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from src.model import MiniSkydiveRunner
from src.paths import CKPT_DIR, FEATURES_DIR
from src.protocol import COORD_OPCODES, MOVE_OPCODES

VAL_FEAT_DIR = FEATURES_DIR / "val"


def main():
    device = torch.device("cuda")
    runner = MiniSkydiveRunner(CKPT_DIR, device=device, load_mimi=False, rollover_tokens=99999)
    val_files = sorted(VAL_FEAT_DIR.glob("ep_*.pt"))
    assert val_files, f"No val feature files in {VAL_FEAT_DIR}"

    tot_w_gt, tot_w_ok = 0, 0
    tot_act_gt, tot_act_ok = 0, 0
    tot_coord_gt, tot_coord_exact, tot_coord_near = 0, 0, 0

    # Property-specific metrics
    idle_ticks, idle_false_triggers = 0, 0
    hesitate_wait_ticks, hesitate_premature = 0, 0
    abort_cases, abort_hit, abort_latencies = 0, 0, []
    switch_cases, switch_hit = 0, 0
    load_wait_ticks, load_double_clicks = 0, 0

    by_scenario = defaultdict(lambda: [0, 0])  # [ok, tot]
    by_source = defaultdict(lambda: [0, 0])
    tick_ms = []

    for fpath in val_files:
        ep = torch.load(fpath, weights_only=False)
        runner.reset_session()
        T = ep["T"]
        vis_all = ep["vis_embeds"]  # [T, N_vis, 1024]
        aud_all = ep["aud_feats"]   # [T, 2, 512]
        gt_actions = ep["actions"]  # list of (op, x, y)
        scenario = ep["scenario"]
        source = ep["source"]
        events = ep["events"]

        preds = []
        for t in range(T):
            ts = time.perf_counter()
            act = runner.step_from_embeds(vis_all[t : t + 1], aud_all[t : t + 1])
            torch.cuda.synchronize()
            tick_ms.append((time.perf_counter() - ts) * 1000.0)
            preds.append(act)

            gt_op, gx, gy = gt_actions[t]
            op_match = act.op == gt_op
            by_scenario[scenario][1] += 1
            by_source[source][1] += 1
            if op_match:
                by_scenario[scenario][0] += 1
                by_source[source][0] += 1

            if gt_op == "W":
                tot_w_gt += 1
                if act.op == "W":
                    tot_w_ok += 1
            else:
                tot_act_gt += 1
                if op_match:
                    tot_act_ok += 1
                if gt_op in COORD_OPCODES and act.op == gt_op and act.x is not None and act.y is not None:
                    tot_coord_gt += 1
                    if act.x == gx and act.y == gy:
                        tot_coord_exact += 1
                    if abs(act.x - gx) <= 1 and abs(act.y - gy) <= 1:
                        tot_coord_near += 1

        # 1) Idle/chatter false trigger rate
        if scenario == "idle_chatter":
            for act in preds:
                idle_ticks += 1
                if act.op != "W":
                    idle_false_triggers += 1

        # 2) Partial utterance premature trigger (must stay W before final color event)
        if scenario == "partial_hesitate" and events:
            cmd_tick = events[0][0]
            for t in range(cmd_tick):
                hesitate_wait_ticks += 1
                if preds[t].op != "W":
                    hesitate_premature += 1

        # 3) Mid-movement abort responsiveness
        if scenario == "interrupt_abort":
            abort_evs = [ev for ev in events if ev[1] == "abort"]
            if abort_evs:
                abort_cases += 1
                at = abort_evs[0][0]
                # Check if model emits A within [at-1, at+2]
                found = None
                for dt in (-1, 0, 1, 2):
                    idx = at + dt
                    if 0 <= idx < T and preds[idx].op == "A":
                        found = max(0, dt)
                        break
                if found is not None:
                    abort_hit += 1
                    abort_latencies.append(found)

        # 4) Mid-movement target switch
        if scenario == "interrupt_switch" and len(events) >= 2:
            switch_cases += 1
            st = events[1][0]
            # Check if model issues movement/click actions after switch tick matching GT direction
            active_nav = (*MOVE_OPCODES, "C")
            gt_post = [t for t in range(st, min(T, st + 6)) if gt_actions[t][0] in active_nav]
            if gt_post:
                hits = sum(
                    1 for t in gt_post
                    if preds[t].op == gt_actions[t][0]
                )
                if hits / len(gt_post) >= 0.5:
                    switch_hit += 1

        # 5) Anti-double-click during 4-tick loading window after C
        for t in range(T):
            if gt_actions[t][0] == "C":
                for lt in range(t + 1, min(T, t + 5)):
                    if gt_actions[lt][0] == "W":
                        load_wait_ticks += 1
                        if preds[lt].op == "C":
                            load_double_clicks += 1

    print("=" * 64)
    print(f"OFFLINE STREAMING EVAL ({len(val_files)} val episodes, stateful KV cache)")
    print("=" * 64)
    print(f"Overall Wait (W) accuracy     : {100*tot_w_ok/max(1,tot_w_gt):.1f}% ({tot_w_ok}/{tot_w_gt})")
    print(f"Overall Active Op accuracy    : {100*tot_act_ok/max(1,tot_act_gt):.1f}% ({tot_act_ok}/{tot_act_gt})")
    print(f"Coord accuracy (exact / ±1)   : {100*tot_coord_exact/max(1,tot_coord_gt):.1f}% / {100*tot_coord_near/max(1,tot_coord_gt):.1f}% ({tot_coord_gt} coords)")
    print("-" * 64)
    print(f"[Prop 1] Idle/Chatter false trigger rate : {100*idle_false_triggers/max(1,idle_ticks):.2f}% ({idle_false_triggers}/{idle_ticks} ticks)")
    print(f"[Prop 2] Partial-speech premature rate   : {100*hesitate_premature/max(1,hesitate_wait_ticks):.2f}% ({hesitate_premature}/{hesitate_wait_ticks} ticks)")
    print(f"[Prop 3] Mid-motion Abort ('A') hit rate : {100*abort_hit/max(1,abort_cases):.1f}% ({abort_hit}/{abort_cases}), avg_delay={np.mean(abort_latencies) if abort_latencies else -1:.2f} ticks")
    print(f"[Prop 4] Mid-motion Switch redirect rate : {100*switch_hit/max(1,switch_cases):.1f}% ({switch_hit}/{switch_cases})")
    print(f"[Prop 5] Loading-window double-click rate: {100*load_double_clicks/max(1,load_wait_ticks):.2f}% ({load_double_clicks}/{load_wait_ticks} ticks)")
    print("-" * 64)
    print("Per-scenario op accuracy:")
    for sc, (ok, tot) in sorted(by_scenario.items()):
        print(f"  {sc:20s}: {100*ok/max(1,tot):.1f}% ({ok}/{tot})")
    print("Per-source op accuracy:")
    for src, (ok, tot) in sorted(by_source.items()):
        print(f"  {src:20s}: {100*ok/max(1,tot):.1f}% ({ok}/{tot})")
    print("-" * 64)
    print(f"Streaming LLM step latency (excl. warmup): median={np.median(tick_ms[20:]):.2f} ms, p95={np.percentile(tick_ms[20:], 95):.2f} ms")


if __name__ == "__main__":
    main()
