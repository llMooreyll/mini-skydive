# Mini-Skydive

A minimal research prototype exploring a **native, turnless, audio-visual-action streaming model** inspired by OpenAI Skydive—running locally on a single consumer GPU (12 GB VRAM).

Unlike modular pipeline approaches that stitch together external VAD, ASR, screenshot diffs, and separate planner/grounding APIs, **Mini-Skydive** feeds continuous raw video frames and causal streaming audio features directly into a single hybrid vision-language backbone on a fixed **160 ms (6.25 Hz)** physical clock, autoregressively emitting atomic cursor/overlay actions or autonomous silence (`W`) every tick.

> **Status:** Early proof-of-concept (PoC) on an 8×5 discrete sandbox canvas with a closed Mandarin voice command vocabulary. See [Measured Performance & Limitations](#measured-performance--limitations) for exact numbers and known boundaries.

---

## Demo

![Mini-Skydive 6.25 Hz live streaming demo](assets/demo_preview.gif)

Watch the full recordings with synchronized 24 kHz audio:
- **Live desktop session (2K @ 30 FPS, continuous unbroken KV cache across two tasks):** [assets/demo_real_desktop.mp4](assets/demo_real_desktop.mp4)
- **Closed-loop sandbox showcase (direct voice command + mid-motion target switch with waveform HUD):** [assets/demo_skydive.mp4](assets/demo_skydive.mp4)

---

## Core Technical Path

| Component | Implementation | Role |
| --- | --- | --- |
| **Backbone** | `Qwen/Qwen3.5-0.8B-Base` | Base VLM (no chat-turn prior); 3:1 Gated DeltaNet + Full Attention hybrid (`hidden_size=1024`) with native 3D M-RoPE |
| **Streaming Audio Encoder** | `kyutai/mimi` (frozen) | Purely causal streaming encoder at **12.5 Hz (80 ms/frame)** outputting 512-d continuous latents with incremental state (`use_streaming=True`)—**no ASR text intermediary** |
| **Multimodal Bridge** | `MultimodalBridge` (~1.5M trainable params) | `LayerNorm + 2-layer GELU MLP (512 -> 1024 -> 1024)` + learned `<tick>` and `<act>` boundary embeddings |
| **Adaptation** | BF16 PyTorch + PEFT LoRA (`r=16`, language layers only) | Merged into base weights via `merge_and_unload()` for zero-overhead inference; sparse action-only `lm_head` loss during training |
| **Physical Clock** | **160 ms / Tick (6.25 Hz)** | Each tick injects 1 frame (`256×160` -> 40 merged ViT tokens = 8×5 grid, 1:1 aligned with 32×32 px cells) + 2 Mimi audio frames (2 tokens) |
| **Action Protocol** | Constrained-decoded single-token opcodes | `W` (Wait/Silence), `U`/`D`/`L`/`R` (1-cell cursor step), `C` (Click), `A` (Abort/Clear), `O x y` (3-token overlay ring at cell `x∈[0..7], y∈[0..4]`) |

### Per-Tick Interleaved Timeline (160 ms)

```text
[Tick t]  (persistent KV + DeltaNet recurrent state, native 3D M-RoPE)
  ├─ <tick_embed>          (1 token)
  ├─ Vision Embeddings     (40 tokens = 8×5 merged patches of 256×160 RGB)
  ├─ Audio Embeddings      (2 tokens = 2×80 ms causal Mimi latents via AudioProjector)
  ├─ <act_embed>           (1 token)
  └─ Action Output         (1 token for W/U/D/L/R/C/A, or 3 tokens for O x y; logit-masked)
```

### Target Properties Modeled End-to-End

1. **Zero-ASR continuous audio-visual fusion:** Raw 160 ms PCM chunks flow directly through streaming Mimi into the LLM embedding space alongside live screen frames.
2. **Model-intrinsic temporal awareness (`W`):** Silence/wait is predicted natively by the model rather than delegated to external VAD/endpointing rules (trained with down-weighted `W` loss to prevent collapse to permanent silence).
3. **Half-sentence patience & mid-motion interruption:** Trained on synthetic continuous timelines covering idle chatter rejection, partial-utterance hesitation, mid-movement abort (`A`), mid-movement target switching, and post-click loading-window anti-double-click.
4. **0 ms hardware preemption:** Moving the physical mouse or pressing `Esc` in `src/live_demo.py` immediately revokes AI control and issues `A`.

---

## Measured Performance & Limitations

Evaluated with `python -m src.eval_closed_loop` (60 end-to-end live closed-loop rollouts running ViT + streaming Mimi + merged LoRA on an RTX 5070 Laptop 12 GB GPU, under randomized bandpass EQ, room reverb, loudness scaling, and real USB microphone background noise):

- **Full-stack per-tick latency:** **41.0 ms median / 49.1 ms p95** (budget: 160 ms @ 6.25 Hz; measured with PyTorch reference `causal_conv1d` fallback)
- **Closed-loop scenario success (v2, 60 rollouts):**
  - `idle_chatter` (silence / chatter rejection): **90.0%** (9/10)
  - `interrupt_abort` (mid-motion voice stop): **90.0%** (9/10)
  - `partial_hesitate` (wait until final keyword): **40.0%** (4/10)
  - `click_wait_load` (navigate + click + no double-click while loading): **30.0%** (3/10)
  - `interrupt_switch` (redirect to new target mid-flight): **30.0%** (3/10)
  - `circle_overlay` (direct 3-token `O x y` grounding + abort clear): **0.0%** (0/10)
  - **Overall closed-loop success:** **46.7%** (28/60)

### Current Limitations

- **Sandbox environment only:** Tested on a synthetic `256×160` 8×5 colored-button canvas (`src/canvas.py`), not yet connected to a real OS desktop (`PipeWire + uinput + gtk4-layer-shell + evdev` bridge is unimplemented).
- **Resolution vs. fixed-clock token budget:** At 45+ tokens/tick (6.25 Hz), the session hits `rollover_tokens=3600` (~12.8 s) and resets `past_key_values`. Scaling to 1080p/2K real UIs requires visual token sparsity (e.g., frame-diff token dropping) and sliding/hierarchical KV memory instead of hard resets.
- **Closed-vocabulary speech:** Bypassing ASR with a 1.5M-parameter MLP + 0.8B LoRA trained on 1,200 synthetic episodes works for closed Mandarin command sets, not open-domain dictation or arbitrary multi-step reasoning.
- **Direct coordinate grounding (`O x y`):** On a frozen 0.8B ViT with 1,200 episodes, 1-token relative stepping (`U/D/L/R`) converges far better than direct 3-token absolute cell prediction (`O x y`).

---

## Requirements

- **OS:** Linux (live microphone streaming uses PipeWire `pw-record`; offline training/eval and `--demo-autoplay` only require `ffmpeg` + CUDA)
- **Hardware:** NVIDIA GPU with BF16 support (~5 GB VRAM for training, ~2.5 GB VRAM for live inference)
- **Python:** 3.12+
- **System tools:** `ffmpeg`, `pipewire` (`pw-record`, `pw-play` for live audio demo)

---

## Setup & Reproduction

### 1. Install Environment

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e .
```

### 2. Verify Models & Latency (Step 1)

Downloads `Qwen/Qwen3.5-0.8B-Base` (~1.7 GB) and `kyutai/mimi` (~385 MB) from Hugging Face and benchmarks 60 consecutive 160 ms streaming ticks:

```bash
PYTHONPATH=. python scripts/smoke_test.py
```

### 3. Build Voice Clips & Synthetic Streaming Episodes (Step 2)

Generate the closed-vocabulary multi-speaker voice bank with `edge-tts` (24 kHz mono WAV):

```bash
PYTHONPATH=. python scripts/gen_voice_clips.py
```

*(Optional)* Record ~45 seconds of your own microphone commands + room floor noise to improve real-mic robustness:

```bash
PYTHONPATH=. python scripts/record_my_voice.py
```

*(Optional)* Augment with a local [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) installation:

```bash
/path/to/GPT-SoVITS/.venv/bin/python scripts/clone_user_voice.py \
  --gsv-root /path/to/GPT-SoVITS \
  --ref-wav /path/to/5s_ref.wav \
  --ref-text "Transcript of reference clip"
```

Synthesize streaming audio-visual episodes (1,200 train / 100 val) and precompute frozen Vision + Mimi features:

```bash
PYTHONPATH=. python -m src.synth_episodes --n_train 1200 --n_val 100
PYTHONPATH=. python -m src.precompute_features
```

### 4. Train AudioProjector + Qwen3.5 LoRA (Step 3)

```bash
PYTHONPATH=. python -m src.train --epochs 8 --grad_accum 4 --lr_lora 2e-4 --lr_bridge 1e-3
```

Best checkpoints are saved to `checkpoints/mini_skydive_v2/` (override via `MINI_SKYDIVE_CKPT_DIR` / `MINI_SKYDIVE_DATA_DIR`).

### 5. Evaluate (Step 4)

```bash
# Offline stateful KV/DeltaNet evaluation on validation features
PYTHONPATH=. python -m src.eval_stream

# Full-stack live closed-loop evaluation (live ViT + live Mimi + merged LoRA)
PYTHONPATH=. python -m src.eval_closed_loop
```

### 6. Run Live Interactive Demo (Step 5)

```bash
# Interactive microphone mode (PipeWire + Pygame sandbox)
./run_live.sh

# Automated closed-loop demo playback (two tasks on one continuous KV cache)
./run_live.sh --demo-autoplay
```

**Interactive controls:**
- Speak Mandarin commands into your mic (e.g., `点红的`, `圈蓝的`, `停`, `不对换绿的`, `帮我点一下那个...黄的`)
- `[1]`–`[5]`: Inject sample voice commands (`click_red`, `click_blue`, `circle_green`, `abort`, `switch_blue`)
- Move mouse / `[Esc]`: Instant 0 ms hardware override
- `[Space]`: Resume AI control (resets session cache)
- `[R]`: Randomize button layout | `[+]`/`[-]`: Adjust mic gain | `[Q]`: Quit

---

## Project Layout

```text
mini-skydive/
├── assets/                     # Demo videos & inline GIF preview
├── src/
│   ├── paths.py                # Portable project/data/checkpoint path resolution
│   ├── protocol.py             # 8×5 ViT-aligned grid, 6.25 Hz clock & constrained action vocab
│   ├── canvas.py               # 256×160 virtual sandbox canvas (shared by training & live demo)
│   ├── model.py                # Frozen Mimi + Qwen3.5 ViT + MultimodalBridge + streaming runner
│   ├── synth_episodes.py       # Synthetic continuous audio-visual episode generator
│   ├── precompute_features.py  # Offline frozen ViT & streaming Mimi feature caching
│   ├── train.py                # Joint BF16 training with sparse action-only lm_head loss
│   ├── eval_stream.py          # Offline stateful streaming evaluation
│   ├── eval_closed_loop.py     # End-to-end live closed-loop evaluation
│   └── live_demo.py            # Real-time PipeWire mic + Pygame 6.25 Hz demo loop
├── scripts/
│   ├── smoke_test.py           # Dimension, streaming cache & per-tick latency verification
│   ├── gen_voice_clips.py      # Multi-speaker edge-tts command bank generator
│   ├── record_my_voice.py      # Optional PipeWire microphone command recorder
│   ├── clone_user_voice.py     # Optional local GPT-SoVITS voice cloning augmentation
│   ├── record_demo_video.py    # Renders synchronized closed-loop MP4 with HUD waveform
│   └── record_real_desktop.py  # Captures Wayland/niri desktop session via grim + ffmpeg
├── run_live.sh                 # Launch wrapper for src.live_demo
├── pyproject.toml
└── LICENSE                     # GNU GPL v3.0
```

---

## Roadmap

- **Sparse visual streaming:** Differential patch-token dropping so static desktop regions stop saturating the KV cache and eliminate the ~12.8 s context rollover.
- **Sliding / two-timescale memory:** Replace full KV resets with sliding-window attention on the 1/4 full-attention layers while preserving constant-memory DeltaNet states.
- **Dual-resolution (foveated) perception:** Low-res global tick stream + on-demand high-res crops around cursor/target regions for real 1080p/2K UIs.
- **Fast/slow decoupling:** Pair this 6.25 Hz streaming controller (System-1 trigger/interrupt/wait/visual servo) with an asynchronous open-vocabulary planner (System-2) and native Wayland execution (`PipeWire + uinput + gtk4-layer-shell + evdev`).

---

## License

This project is licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE) for details.
