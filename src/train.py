"""Step 3: Jointly train MultimodalBridge (AudioProjector + markers) and Qwen3.5-0.8B-Base LoRA.

Uses sparse lm_head projection (computing logits ONLY on action token positions)
for ~3x faster training and ~2.5 GB lower VRAM peak on RTX 5070 12GB.
"""

import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from src.model import (
    MultimodalBridge,
    attach_lora,
    build_training_sequence,
    load_base_qwen,
)
from src.paths import CKPT_DIR, FEATURES_DIR as DATA_ROOT
from src.protocol import ActionVocab


def compute_episode_loss(model, bridge, embed_tokens, vocab, ep, device, dtype):
    vis_embeds = ep["vis_embeds"].to(device=device, dtype=dtype)
    aud_feats = ep["aud_feats"].to(device=device, dtype=dtype)
    actions = ep["actions"]

    inputs_embeds, pos_3d, labels, weights = build_training_sequence(
        embed_tokens, bridge, vocab, vis_embeds, aud_feats, actions
    )

    # Access underlying language_model & lm_head cleanly through PeftModel
    qwen_cg = model.base_model.model
    lm = qwen_cg.model.language_model
    lm_head = qwen_cg.lm_head

    lm_out = lm(
        inputs_embeds=inputs_embeds,
        position_ids=pos_3d,
        use_cache=False,
    )
    hidden = lm_out.last_hidden_state[:, :-1, :]  # [1, L-1, 1024]
    shift_lbl = labels[:, 1:]
    shift_w = weights[:, 1:]

    mask = shift_lbl != -100
    active_h = hidden[mask]       # [N_act, 1024]
    active_lbl = shift_lbl[mask]  # [N_act]
    active_w = shift_w[mask]      # [N_act]

    logits = lm_head(active_h).float()  # [N_act, V]
    per_tok = F.cross_entropy(logits, active_lbl, reduction="none")
    loss = (per_tok * active_w).sum() / active_w.sum().clamp_min(1e-6)

    # Track breakdown stats (detached)
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        wait_mask = active_lbl == vocab.wait_id
        op_mask = torch.isin(active_lbl, torch.tensor(vocab.opcode_ids, device=device)) & (~wait_mask)
        coord_mask = (~wait_mask) & (~op_mask)
        stats = {
            "w_ok": int((preds[wait_mask] == active_lbl[wait_mask]).sum().item()),
            "w_tot": int(wait_mask.sum().item()),
            "op_ok": int((preds[op_mask] == active_lbl[op_mask]).sum().item()),
            "op_tot": int(op_mask.sum().item()),
            "c_ok": int((preds[coord_mask] == active_lbl[coord_mask]).sum().item()),
            "c_tot": int(coord_mask.sum().item()),
        }
    return loss, stats


def merge_stats(acc: dict, s: dict):
    for k, v in s.items():
        acc[k] = acc.get(k, 0) + v


def fmt_stats(s: dict) -> str:
    w = 100.0 * s["w_ok"] / max(1, s["w_tot"])
    op = 100.0 * s["op_ok"] / max(1, s["op_tot"])
    co = 100.0 * s["c_ok"] / max(1, s["c_tot"])
    return f"W={w:.1f}%({s['w_ok']}/{s['w_tot']}) ActiveOp={op:.1f}%({s['op_ok']}/{s['op_tot']}) Coord={co:.1f}%({s['c_ok']}/{s['c_tot']})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_bridge", type=float, default=1e-3)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume LoRA + bridge weights from CKPT_DIR")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    train_files = sorted((DATA_ROOT / "train").glob("ep_*.pt"))
    val_files = sorted((DATA_ROOT / "val").glob("ep_*.pt"))
    assert len(train_files) > 0, f"No training feature files in {DATA_ROOT / 'train'}"
    print(f"Found {len(train_files)} train episodes, {len(val_files)} val episodes")

    # Preload into RAM? Keep lazy loading (only ~30ms per 600MB) to preserve host RAM!
    base_qwen, processor = load_base_qwen(device, dtype)
    if args.resume and (CKPT_DIR / "lora").exists():
        from peft import PeftModel
        print(f"Resuming LoRA from {CKPT_DIR / 'lora'}...")
        model = PeftModel.from_pretrained(base_qwen, str(CKPT_DIR / "lora"), is_trainable=True)
    else:
        model = attach_lora(base_qwen, r=args.lora_r, lora_alpha=args.lora_r * 2)
    # No gradient checkpointing needed on 12GB VRAM (~4-5 GB peak) -> ~2x faster backward pass!
    model.print_trainable_parameters()

    vocab = ActionVocab(processor.tokenizer)
    embed_tokens = model.get_input_embeddings()
    bridge = MultimodalBridge(
        audio_dim=512,
        hidden_size=base_qwen.config.text_config.hidden_size,
    ).to(device=device, dtype=dtype)
    if args.resume and (CKPT_DIR / "bridge.pt").exists():
        print(f"Resuming MultimodalBridge from {CKPT_DIR / 'bridge.pt'}...")
        bridge.load_state_dict(torch.load(CKPT_DIR / "bridge.pt", map_location=device, weights_only=True))
    print(f"MultimodalBridge trainable params: {sum(p.numel() for p in bridge.parameters()):,}")

    lora_params = [p for p in model.parameters() if p.requires_grad]
    bridge_params = list(bridge.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": bridge_params, "lr": args.lr_bridge, "weight_decay": 0.01},
        ]
    )

    total_steps = math.ceil(len(train_files) / args.grad_accum) * args.epochs
    warmup_steps = max(10, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        model.train()
        bridge.train()
        order = rng.permutation(len(train_files))
        ep_losses = []
        tr_stats = {}
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for i, idx in enumerate(order):
            ep = torch.load(train_files[idx], weights_only=False)
            loss, s = compute_episode_loss(model, bridge, embed_tokens, vocab, ep, device, dtype)
            (loss / args.grad_accum).backward()
            ep_losses.append(float(loss.item()))
            merge_stats(tr_stats, s)

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(lora_params + bridge_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if (i + 1) % 150 == 0 or (i + 1) == len(order):
                dt = time.perf_counter() - t0
                print(
                    f"Epoch {epoch}/{args.epochs} [{i+1}/{len(order)}] "
                    f"loss={np.mean(ep_losses[-150:]):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"{dt:.1f}s | {fmt_stats(tr_stats)}",
                    flush=True,
                )

        # Validation
        model.eval()
        bridge.eval()
        val_losses = []
        val_stats = {}
        with torch.no_grad():
            for vf in val_files:
                ep = torch.load(vf, weights_only=False)
                vloss, vs = compute_episode_loss(model, bridge, embed_tokens, vocab, ep, device, dtype)
                val_losses.append(float(vloss.item()))
                merge_stats(val_stats, vs)

        mean_val = float(np.mean(val_losses))
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f">>> Epoch {epoch} VAL loss={mean_val:.4f} | {fmt_stats(val_stats)} | PeakVRAM={peak_gb:.2f} GB",
            flush=True,
        )

        if mean_val < best_val_loss:
            best_val_loss = mean_val
            model.save_pretrained(str(CKPT_DIR / "lora"))
            torch.save(bridge.state_dict(), CKPT_DIR / "bridge.pt")
            print(f"    [Saved best checkpoint -> {CKPT_DIR} (val_loss={best_val_loss:.4f})]", flush=True)


if __name__ == "__main__":
    main()
