"""Precompute frozen Vision (Qwen3.5 ViT) and Streaming Audio (kyutai/mimi) features
for all synthesized train/val episodes so Step 3 training runs at maximum speed.
"""

import time
from pathlib import Path
import torch

from src.model import StreamingMimiEncoder, VisionFrameEncoder, load_base_qwen
from src.paths import EPISODES_DIR, FEATURES_DIR


def main():
    device = torch.device("cuda")
    dtype = torch.bfloat16

    print("Loading frozen Qwen3.5 ViT + kyutai/mimi...")
    qwen, processor = load_base_qwen(device, dtype)
    qwen.eval()
    vis_enc = VisionFrameEncoder(qwen, processor, device, dtype)
    mimi_enc = StreamingMimiEncoder(device)

    for split in ("train", "val"):
        in_dir = EPISODES_DIR / split
        out_dir = FEATURES_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(in_dir.glob("ep_*.pt"))
        t0 = time.perf_counter()
        vis_shape = None
        aud_shape = None
        for idx, fpath in enumerate(files):
            out_path = out_dir / fpath.name
            if out_path.exists():
                continue
            ep = torch.load(fpath, weights_only=False)
            vis_embeds = vis_enc.encode_frames_batch(ep["frames"], batch_size=24).cpu()  # [T, N_vis, 1024] bf16
            aud_feats = mimi_enc.encode_episode_streaming(ep["wav"]).to(torch.float16).cpu()  # [T, 2, 512] fp16
            vis_shape = tuple(vis_embeds.shape)
            aud_shape = tuple(aud_feats.shape)
            torch.save(
                {
                    "scenario": ep["scenario"],
                    "source": ep["source"],
                    "speaker": ep["speaker"],
                    "T": ep["T"],
                    "vis_embeds": vis_embeds,
                    "aud_feats": aud_feats,
                    "actions": ep["actions"],
                    "events": ep["events"],
                    "audio_log": ep["audio_log"],
                },
                out_path,
            )
            if (idx + 1) % 50 == 0 or (idx + 1) == len(files):
                dt = time.perf_counter() - t0
                print(f"[{split}] Precomputed {idx + 1}/{len(files)} in {dt:.1f}s "
                      f"(vis={vis_shape}, aud={aud_shape})")


if __name__ == "__main__":
    main()
