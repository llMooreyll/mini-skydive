"""Step 1 Smoke Test:
Verify Qwen3.5-0.8B-Base (vision + language incremental cache) and kyutai/mimi
(streaming 80ms audio encoder) dimensions, streaming cache compatibility,
VRAM footprint, and per-tick latency on RTX 5070 12GB.
"""

import time
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoFeatureExtractor,
    MimiModel,
)


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main():
    section("0. CUDA & Device Info")
    assert torch.cuda.is_available(), "CUDA not available!"
    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Torch: {torch.__version__}, CUDA: {torch.version.cuda}, BF16: {torch.cuda.is_bf16_supported()}")

    section("1. Load Qwen/Qwen3.5-0.8B-Base")
    t0 = time.perf_counter()
    qwen_id = "Qwen/Qwen3.5-0.8B-Base"
    processor = AutoProcessor.from_pretrained(qwen_id)
    model = AutoModelForImageTextToText.from_pretrained(
        qwen_id,
        dtype=dtype,
    ).to(device)
    model.eval()
    print(f"Loaded {qwen_id} in {time.perf_counter() - t0:.2f}s")
    print(f"Model class: {type(model).__name__}")
    print(f"Text hidden_size: {model.config.text_config.hidden_size}")
    print(f"Vision config: patch={model.config.vision_config.patch_size}, "
          f"merge={model.config.vision_config.spatial_merge_size}, "
          f"out_hidden={model.config.vision_config.out_hidden_size}")
    print(f"VRAM after Qwen3.5 load: {torch.cuda.memory_allocated() / 1e6:.1f} MB")

    section("2. Vision Encoding Test (256x160 frame)")
    img = Image.fromarray(np.random.randint(0, 255, (160, 256, 3), dtype=np.uint8))
    # Force exact 256x160 (40960 pixels -> 10x16 patches -> 5x8 = 40 merged visual tokens)
    ip = processor.image_processor
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size = {"shortest_edge": 256 * 160, "longest_edge": 256 * 160}
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = 256 * 160
        ip.max_pixels = 256 * 160
    img_inputs = ip(images=[img], return_tensors="pt")
    pixel_values = img_inputs["pixel_values"].to(device, dtype=dtype)
    image_grid_thw = img_inputs["image_grid_thw"].to(device)
    print(f"pixel_values: {tuple(pixel_values.shape)}, image_grid_thw: {image_grid_thw.tolist()}")

    def extract_vis(pv, grid):
        vo = model.get_image_features(pixel_values=pv, image_grid_thw=grid)
        if hasattr(vo, "pooler_output"):
            vo = vo.pooler_output
        if isinstance(vo, (list, tuple)):
            vo = vo[0]
        if vo.dim() == 2:
            vo = vo.unsqueeze(0)
        return vo

    with torch.no_grad():
        vis_embeds = extract_vis(pixel_values, image_grid_thw)
        print(f"vis_embeds shape: {tuple(vis_embeds.shape)}, dtype: {vis_embeds.dtype}")

    # Benchmark vision encode speed
    torch.cuda.synchronize()
    v_times = []
    with torch.no_grad():
        for _ in range(20):
            ts = time.perf_counter()
            _ = extract_vis(pixel_values, image_grid_thw)
            torch.cuda.synchronize()
            v_times.append((time.perf_counter() - ts) * 1000)
    print(f"Vision encode latency (256x160): median={np.median(v_times):.2f} ms, p95={np.percentile(v_times, 95):.2f} ms")

    section("3. Load kyutai/mimi & Test Continuous Causal Features (80ms/frame)")
    t0 = time.perf_counter()
    mimi_id = "kyutai/mimi"
    mimi_fe = AutoFeatureExtractor.from_pretrained(mimi_id)
    mimi = MimiModel.from_pretrained(mimi_id).to(device)
    mimi.eval()
    print(f"Loaded {mimi_id} in {time.perf_counter() - t0:.2f}s")
    print(f"Mimi sampling_rate={mimi.config.sampling_rate}, frame_rate={mimi.config.frame_rate}, "
          f"hidden_size={mimi.config.hidden_size}, use_causal_conv={mimi.config.use_causal_conv}")
    print(f"VRAM after Qwen3.5 + Mimi: {torch.cuda.memory_allocated() / 1e6:.1f} MB")

    # Test full vs chunked continuous encoder features
    sr = int(mimi.config.sampling_rate)  # 24000
    chunk_samples = int(sr * 0.16)  # 3840 samples = 160ms = 2 frames at 12.5 Hz
    n_chunks = 10
    full_wav = np.random.randn(chunk_samples * n_chunks).astype(np.float32) * 0.1
    wav_tensor = torch.from_numpy(full_wav).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, L]

    with torch.no_grad():
        # Full-sequence encode up to continuous pre-quantizer embeddings
        enc_hidden = mimi.encoder(wav_tensor)  # [1, 512, 20]
        enc_tf = mimi.encoder_transformer(enc_hidden.transpose(1, 2), use_cache=False)
        full_feats = enc_tf.last_hidden_state  # [1, 20, 512]
        print(f"Full wav {tuple(wav_tensor.shape)} -> encoder {tuple(enc_hidden.shape)} -> transformer {tuple(full_feats.shape)}")

        # Check MimiModel's built-in streaming cache API
        import inspect
        print("mimi.encoder.forward sig:", inspect.signature(mimi.encoder.forward))
        print("mimi.encode sig:", inspect.signature(mimi.encode))

        # Test streaming encode via mimi.encode(use_streaming=True) or encoder_past_key_values
        try:
            enc_out_full = mimi.encode(wav_tensor, return_dict=True)
            print("mimi.encode full audio_codes:", tuple(enc_out_full.audio_codes.shape))
        except Exception as e:
            print("mimi.encode full error:", repr(e))

        # Test streaming chunk-by-chunk using MimiModel's native streaming support if present
        padding_cache = None
        past_kv = None
        m_times = []
        chunk_feats_list = []
        for i in range(n_chunks):
            c_wav = wav_tensor[:, :, i * chunk_samples : (i + 1) * chunk_samples]
            ts = time.perf_counter()
            # Try calling encoder with padding_cache
            enc_sig = inspect.signature(mimi.encoder.forward).parameters
            if "padding_cache" in enc_sig:
                c_enc = mimi.encoder(c_wav, padding_cache=padding_cache)
                if isinstance(c_enc, tuple):
                    c_enc, padding_cache = c_enc
            else:
                c_enc = mimi.encoder(c_wav)
            tf_out = mimi.encoder_transformer(
                c_enc.transpose(1, 2),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = tf_out.past_key_values
            c_feat = tf_out.last_hidden_state
            torch.cuda.synchronize()
            m_times.append((time.perf_counter() - ts) * 1000)
            chunk_feats_list.append(c_feat)
        stream_feats = torch.cat(chunk_feats_list, dim=1)
        max_diff = (stream_feats - full_feats).abs().max().item()
        mean_diff = (stream_feats - full_feats).abs().mean().item()
        print(f"Streaming 10x160ms feats: {tuple(stream_feats.shape)}, "
              f"max_diff_vs_full={max_diff:.5f}, mean_diff={mean_diff:.5f}")
        print(f"Mimi 160ms chunk latency: median={np.median(m_times):.2f} ms, p95={np.percentile(m_times, 95):.2f} ms")

    section("4. 60-Tick Interleaved Incremental KV/HybridCache Benchmark")
    # Simulate 60 consecutive 160ms ticks (9.6 seconds) with:
    # 1 tick_tok + 40 vis_embeds + 2 audio_embeds + 1 act_tok -> decode 3 action tokens
    hidden = model.config.text_config.hidden_size
    audio_proj = torch.nn.Sequential(
        torch.nn.Linear(mimi.config.hidden_size, hidden),
        torch.nn.GELU(),
        torch.nn.Linear(hidden, hidden),
    ).to(device=device, dtype=dtype)

    embed_tokens = model.get_input_embeddings()
    tick_tok_emb = embed_tokens(torch.tensor([[1]], device=device))  # [1, 1, 1024]
    act_tok_emb = embed_tokens(torch.tensor([[2]], device=device))   # [1, 1, 1024]

    # Inspect language model forward signature (check whether model.model.language_model or model directly accepts inputs_embeds + past_key_values)
    lm = model.model.language_model if hasattr(model.model, "language_model") else model
    print(f"Language backbone class: {type(lm).__name__}")
    print(f"Full model forward sig: {inspect.signature(model.forward)}")

    past_key_values = None
    cur_pos = 0
    tick_latencies = []
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for t in range(60):
            ts = time.perf_counter()
            # 1) Vision encode (256x160 -> 40 tokens)
            v_emb = extract_vis(pixel_values, image_grid_thw)  # [1, 40, 1024]

            # 2) Audio project (2 frames -> 2 tokens)
            a_emb = audio_proj(chunk_feats_list[t % n_chunks].to(dtype))  # [1, 2, 1024]

            # 3) Concat tick input embeds: [1, 44, 1024]
            tick_in = torch.cat([tick_tok_emb, v_emb, a_emb, act_tok_emb], dim=1)
            seq_len = tick_in.shape[1]

            # Build explicit 3D MRoPE position_ids [3, 1, seq_len] (1D monotonic works cleanly across ticks)
            pos_1d = torch.arange(cur_pos, cur_pos + seq_len, device=device, dtype=torch.long)
            pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)
            cache_pos = pos_1d

            out = model(
                inputs_embeds=tick_in,
                position_ids=pos_3d,
                cache_position=cache_pos,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cur_pos += seq_len

            # 4) Decode 3 atomic action tokens
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(3):
                step_emb = embed_tokens(next_tok)
                p1 = torch.tensor([cur_pos], device=device, dtype=torch.long)
                p3 = p1.view(1, 1, 1).expand(3, 1, 1)
                out = model(
                    inputs_embeds=step_emb,
                    position_ids=p3,
                    cache_position=p1,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = out.past_key_values
                cur_pos += 1
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            torch.cuda.synchronize()
            tick_latencies.append((time.perf_counter() - ts) * 1000)

    peak_vram = torch.cuda.max_memory_allocated() / 1e6
    print(f"Total sequence length after 60 ticks: {cur_pos} tokens")
    print(f"Per-tick latency (excl. warmup): median={np.median(tick_latencies[5:]):.2f} ms, "
          f"p95={np.percentile(tick_latencies[5:], 95):.2f} ms, "
          f"max={np.max(tick_latencies[5:]):.2f} ms (budget: 160 ms)")
    print(f"Peak VRAM during 60-tick live stream: {peak_vram:.1f} MB")
    print("SMOKE TEST PASSED!")


if __name__ == "__main__":
    main()
