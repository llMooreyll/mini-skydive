"""Core Mini-Skydive model components (Route B):
- StreamingMimiEncoder : Frozen kyutai/mimi producing exact 12.5 Hz (80ms) continuous 512d features
- VisionFrameEncoder   : Frozen Qwen3.5 ViT producing compact 40-token (256x160) 1024d embeddings
- MultimodalBridge     : Trainable AudioProjector (512->1024) + learned tick/act marker embeddings
- MiniSkydiveModel     : Combined training & zero-overhead incremental live streaming engine
"""

from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    MimiModel,
)

from src.protocol import (
    AUDIO_CHUNK_SAMPLES,
    COORD_OPCODES,
    IMG_H,
    IMG_W,
    Action,
    ActionVocab,
)

QWEN_MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
MIMI_MODEL_ID = "kyutai/mimi"


class StreamingMimiEncoder:
    """Frozen kyutai/mimi causal streaming encoder outputting 12.5 Hz (80ms) 512-dim continuous features."""

    def __init__(self, device: torch.device, model_id: str = MIMI_MODEL_ID):
        self.device = device
        self.model = MimiModel.from_pretrained(model_id).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)  # 512
        self.reset_stream()

    def reset_stream(self):
        self.padding_cache = None
        self.encoder_cache = None

    @torch.no_grad()
    def encode_chunk(self, wav_chunk: np.ndarray) -> torch.Tensor:
        """Encode one 160ms chunk (3840 float32 samples at 24kHz) -> [1, 2, 512] float32 tensor."""
        x = torch.from_numpy(np.asarray(wav_chunk, dtype=np.float32)).to(self.device)
        if x.dim() == 1:
            x = x.view(1, 1, -1)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        enc_out = self.model.encoder(
            x,
            cache=self.encoder_cache,
            padding_cache=self.padding_cache,
            use_streaming=True,
        )
        self.encoder_cache = enc_out.cache
        self.padding_cache = enc_out.padding_cache
        return enc_out.latents.transpose(1, 2)  # [1, 2, 512]

    @torch.no_grad()
    def encode_episode_streaming(self, wav_full: np.ndarray) -> torch.Tensor:
        """Encode a full T-tick audio waveform chunk-by-chunk (identical to live inference) -> [T, 2, 512]."""
        self.reset_stream()
        n_ticks = len(wav_full) // AUDIO_CHUNK_SAMPLES
        chunks = []
        for t in range(n_ticks):
            c = wav_full[t * AUDIO_CHUNK_SAMPLES : (t + 1) * AUDIO_CHUNK_SAMPLES]
            chunks.append(self.encode_chunk(c).squeeze(0))  # [2, 512]
        return torch.stack(chunks, dim=0)  # [T, 2, 512]


class VisionFrameEncoder:
    """Extracts compact fixed-resolution visual embeddings from Qwen3.5's frozen Vision Tower."""

    def __init__(self, qwen_model, processor, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        self.qwen_model = qwen_model
        self.ip = processor.image_processor
        self.device = device
        self.dtype = dtype

    def _preprocess(self, images: List[Image.Image]) -> Tuple[torch.Tensor, torch.Tensor]:
        # do_resize=False keeps exact 256x160 -> grid [1, 10, 16] -> 40 visual tokens!
        inp = self.ip(images=images, do_resize=False, return_tensors="pt")
        pv = inp["pixel_values"].to(self.device, dtype=self.dtype)
        grid = inp["image_grid_thw"].to(self.device)
        return pv, grid

    @torch.no_grad()
    def encode_frame(self, img: Image.Image) -> torch.Tensor:
        """Encode one 256x160 PIL image -> [1, N_vis, 1024] bf16 tensor."""
        if img.size != (IMG_W, IMG_H):
            img = img.resize((IMG_W, IMG_H), Image.BILINEAR)
        pv, grid = self._preprocess([img])
        vo = self.qwen_model.get_image_features(pixel_values=pv, image_grid_thw=grid)
        if hasattr(vo, "pooler_output"):
            vo = vo.pooler_output
        if isinstance(vo, (list, tuple)):
            vo = vo[0]
        if vo.dim() == 2:
            vo = vo.unsqueeze(0)
        return vo

    @torch.no_grad()
    def encode_frames_batch(self, frames_uint8: np.ndarray, batch_size: int = 16) -> torch.Tensor:
        """Encode [T, 160, 256, 3] uint8 frames -> [T, N_vis, 1024] bf16 tensor."""
        out_list = []
        T = frames_uint8.shape[0]
        for i in range(0, T, batch_size):
            imgs = [Image.fromarray(frames_uint8[j]) for j in range(i, min(T, i + batch_size))]
            pv, grid = self._preprocess(imgs)
            vo = self.qwen_model.get_image_features(pixel_values=pv, image_grid_thw=grid)
            if hasattr(vo, "pooler_output"):
                vo = vo.pooler_output
            if isinstance(vo, (list, tuple)):
                out_list.extend(vo)
            else:
                # Split evenly across batch
                n_b = len(imgs)
                out_list.extend(vo.view(n_b, -1, vo.shape[-1]).unbind(0))
        return torch.stack(out_list, dim=0)  # [T, N_vis, 1024]


class MultimodalBridge(nn.Module):
    """Trainable AudioProjector (512 -> 1024) + learned Tick/Action boundary marker embeddings."""

    def __init__(self, audio_dim: int = 512, hidden_size: int = 1024):
        super().__init__()
        self.audio_norm = nn.LayerNorm(audio_dim)
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.tick_embed = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.act_embed = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)

    def project_audio(self, aud_feats: torch.Tensor) -> torch.Tensor:
        return self.audio_proj(self.audio_norm(aud_feats))


def load_base_qwen(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(QWEN_MODEL_ID, dtype=dtype).to(device)
    return model, processor


def attach_lora(qwen_model, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """Freeze vision encoder & base weights; attach LoRA to language layers (attention + DeltaNet + MLP)."""
    for p in qwen_model.parameters():
        p.requires_grad_(False)

    # Target linear projections inside language_model only (skip visual tower)
    target_suffixes = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
    }
    matched_modules = set()
    for name, mod in qwen_model.named_modules():
        if "visual" in name:
            continue
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in target_suffixes:
                matched_modules.add(leaf)

    # Use regex to strictly restrict LoRA to language_model.* so visual tower stays frozen
    pattern = r".*language_model.*\.(" + "|".join(sorted(matched_modules)) + r")$"
    cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=pattern,
    )
    peft_model = get_peft_model(qwen_model, cfg)
    return peft_model


VIS_GRID_H = 5  # 160 / 32
VIS_GRID_W = 8  # 256 / 32


def make_vision_pos_3d(start_rope: int, device: torch.device, h: int = VIS_GRID_H, w: int = VIS_GRID_W) -> Tuple[torch.Tensor, int]:
    """Build Qwen3.5 native 3D M-RoPE position_ids [3, h*w] for one 2D image frame."""
    t_idx = torch.full((h * w,), start_rope, device=device, dtype=torch.long)
    h_idx = torch.arange(h, device=device, dtype=torch.long).repeat_interleave(w) + start_rope
    w_idx = torch.arange(w, device=device, dtype=torch.long).repeat(h) + start_rope
    return torch.stack([t_idx, h_idx, w_idx], dim=0), start_rope + max(h, w)


def make_1d_pos_3d(start_rope: int, length: int, device: torch.device) -> Tuple[torch.Tensor, int]:
    p = torch.arange(start_rope, start_rope + length, device=device, dtype=torch.long)
    return p.unsqueeze(0).expand(3, -1), start_rope + length


def build_training_sequence(
    embed_tokens: nn.Embedding,
    bridge: MultimodalBridge,
    vocab: ActionVocab,
    vis_embeds: torch.Tensor,  # [T, 40, 1024]
    aud_feats: torch.Tensor,   # [T, 2, 512]
    actions: List[Tuple[str, Optional[int], Optional[int]]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build interleaved single-timeline inputs_embeds, native 3D M-RoPE position_ids, and action labels.

    Returns:
      inputs_embeds : [1, L, 1024]
      position_ids  : [3, 1, L]
      labels        : [1, L]  (-100 everywhere except action token positions)
      token_weights : [1, L]
    """
    device = vis_embeds.device
    dtype = vis_embeds.dtype
    T = vis_embeds.shape[0]
    aud_proj = bridge.project_audio(aud_feats.to(dtype))  # [T, 2, 1024]
    tick_e = bridge.tick_embed.squeeze(0).to(dtype)       # [1, 1024]
    act_e = bridge.act_embed.squeeze(0).to(dtype)         # [1, 1024]

    chunks_emb = []
    chunks_pos = []
    chunks_lbl = []
    chunks_w = []
    rope_pos = 0

    for t in range(T):
        op, ax, ay = actions[t]
        act_ids = vocab.encode_action(Action(op, ax, ay))
        act_id_t = torch.tensor(act_ids, device=device, dtype=torch.long)
        act_tok_e = embed_tokens(act_id_t).to(dtype)  # [k, 1024]

        # [tick(1), vis(40), aud(2), act_marker(1), action_tokens(k)]
        seg_emb = torch.cat([tick_e, vis_embeds[t], aud_proj[t], act_e, act_tok_e], dim=0)
        n_vis = vis_embeds.shape[1]
        n_aud = aud_proj.shape[1]
        k = len(act_ids)
        n_prefix = 1 + n_vis + n_aud + 1

        # Native Qwen3.5 3D M-RoPE positions
        p_tick, rope_pos = make_1d_pos_3d(rope_pos, 1, device)
        p_vis, rope_pos = make_vision_pos_3d(rope_pos, device, VIS_GRID_H, VIS_GRID_W)
        p_rest, rope_pos = make_1d_pos_3d(rope_pos, n_aud + 1 + k, device)
        seg_pos = torch.cat([p_tick, p_vis, p_rest], dim=1)  # [3, n_prefix + k]

        seg_lbl = torch.full((n_prefix + k,), -100, device=device, dtype=torch.long)
        seg_w = torch.zeros((n_prefix + k,), device=device, dtype=torch.float32)

        seg_lbl[n_prefix : n_prefix + k] = act_id_t
        if op == "W":
            seg_w[n_prefix] = 0.12
        elif op in ("A", "C"):
            seg_w[n_prefix] = 3.5
        elif op in ("U", "D", "L", "R"):
            seg_w[n_prefix] = 2.0
        else:
            # O x y
            seg_w[n_prefix] = 2.5
            seg_w[n_prefix + 1 : n_prefix + k] = 2.5

        chunks_emb.append(seg_emb)
        chunks_pos.append(seg_pos)
        chunks_lbl.append(seg_lbl)
        chunks_w.append(seg_w)

    full_emb = torch.cat(chunks_emb, dim=0).unsqueeze(0)
    full_pos = torch.cat(chunks_pos, dim=1).unsqueeze(1)  # [3, 1, L]
    full_lbl = torch.cat(chunks_lbl, dim=0).unsqueeze(0)
    full_w = torch.cat(chunks_w, dim=0).unsqueeze(0)
    return full_emb, full_pos, full_lbl, full_w


class MiniSkydiveRunner:
    """Real-time stateful incremental inference engine with native 3D M-RoPE & zero-overhead LoRA merge."""

    def __init__(
        self,
        checkpoint_dir: Path,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        load_mimi: bool = True,
        rollover_tokens: int = 3600,
    ):
        self.device = device
        self.dtype = dtype
        self.rollover_tokens = rollover_tokens

        base_qwen, self.processor = load_base_qwen(device, dtype)
        peft_model = PeftModel.from_pretrained(base_qwen, str(checkpoint_dir / "lora"))
        # Merge LoRA into base weights for zero-overhead inference latency!
        self.model = peft_model.merge_and_unload()
        self.model.eval()
        self.lm = self.model.model.language_model
        self.lm_head = self.model.lm_head

        self.vocab = ActionVocab(self.processor.tokenizer)
        self.embed_tokens = self.model.get_input_embeddings()
        self.vis_encoder = VisionFrameEncoder(self.model, self.processor, device, dtype)

        self.bridge = MultimodalBridge(
            audio_dim=512,
            hidden_size=base_qwen.config.text_config.hidden_size,
        ).to(device=device, dtype=dtype)
        bridge_state = torch.load(checkpoint_dir / "bridge.pt", map_location=device, weights_only=True)
        self.bridge.load_state_dict(bridge_state)
        self.bridge.eval()

        self.mimi = StreamingMimiEncoder(device) if load_mimi else None

        self.opcode_ids_t = torch.tensor(self.vocab.opcode_ids, device=device, dtype=torch.long)
        self.x_ids_t = torch.tensor(self.vocab.x_ids, device=device, dtype=torch.long)
        self.y_ids_t = torch.tensor(self.vocab.y_ids, device=device, dtype=torch.long)

        self.reset_session()

    def reset_session(self):
        self.past_key_values = None
        self.cur_pos = 0    # physical KV cache token count
        self.rope_pos = 0   # logical 3D M-RoPE position counter
        self.pending_embeds: Optional[torch.Tensor] = None
        if self.mimi is not None:
            self.mimi.reset_stream()

    def _masked_argmax(self, logits_1d: torch.Tensor, allowed_ids: torch.Tensor) -> int:
        sub = logits_1d.index_select(0, allowed_ids)
        return int(allowed_ids[int(sub.argmax().item())].item())

    def _forward_embeds(self, embeds: torch.Tensor, pos_3d: torch.Tensor) -> torch.Tensor:
        """Advance persistent cache by `embeds` [1, S, 1024] with `pos_3d` [3, 1, S]; return last logits [V]."""
        seq_len = embeds.shape[1]
        cache_pos = torch.arange(self.cur_pos, self.cur_pos + seq_len, device=self.device, dtype=torch.long)
        out = self.lm(
            inputs_embeds=embeds,
            position_ids=pos_3d,
            cache_position=cache_pos,
            past_key_values=self.past_key_values,
            use_cache=True,
        )
        self.past_key_values = out.past_key_values
        self.cur_pos += seq_len
        return self.lm_head(out.last_hidden_state[0, -1, :])

    @torch.no_grad()
    def step_from_embeds(self, vis_emb: torch.Tensor, aud_feat: torch.Tensor) -> Action:
        """Run one 160ms tick from vis_emb [1, 40, 1024] & aud_feat [1, 2, 512]."""
        aud_emb = self.bridge.project_audio(aud_feat.to(self.device, dtype=self.dtype))
        parts = []
        pos_parts = []
        if self.pending_embeds is not None:
            n_pend = self.pending_embeds.shape[1]
            p_pend, self.rope_pos = make_1d_pos_3d(self.rope_pos, n_pend, self.device)
            parts.append(self.pending_embeds)
            pos_parts.append(p_pend)
            self.pending_embeds = None

        p_tick, self.rope_pos = make_1d_pos_3d(self.rope_pos, 1, self.device)
        p_vis, self.rope_pos = make_vision_pos_3d(self.rope_pos, self.device, VIS_GRID_H, VIS_GRID_W)
        p_aud_act, self.rope_pos = make_1d_pos_3d(self.rope_pos, aud_emb.shape[1] + 1, self.device)

        parts.extend([
            self.bridge.tick_embed.to(self.dtype),
            vis_emb.to(self.device, dtype=self.dtype),
            aud_emb,
            self.bridge.act_embed.to(self.dtype),
        ])
        pos_parts.extend([p_tick, p_vis, p_aud_act])

        tick_in = torch.cat(parts, dim=1)
        tick_pos = torch.cat(pos_parts, dim=1).unsqueeze(1)  # [3, 1, S]
        logits = self._forward_embeds(tick_in, tick_pos)

        op_id = self._masked_argmax(logits, self.opcode_ids_t)
        op_sym = self.vocab.id_to_sym[op_id]

        if op_sym in COORD_OPCODES:
            op_emb = self.embed_tokens(torch.tensor([[op_id]], device=self.device)).to(self.dtype)
            p_op, self.rope_pos = make_1d_pos_3d(self.rope_pos, 1, self.device)
            logits_x = self._forward_embeds(op_emb, p_op.unsqueeze(1))
            x_id = self._masked_argmax(logits_x, self.x_ids_t)

            x_emb = self.embed_tokens(torch.tensor([[x_id]], device=self.device)).to(self.dtype)
            p_x, self.rope_pos = make_1d_pos_3d(self.rope_pos, 1, self.device)
            logits_y = self._forward_embeds(x_emb, p_x.unsqueeze(1))
            y_id = self._masked_argmax(logits_y, self.y_ids_t)

            self.pending_embeds = self.embed_tokens(torch.tensor([[y_id]], device=self.device)).to(self.dtype)
            act = self.vocab.decode_ids([op_id, x_id, y_id])
        else:
            self.pending_embeds = self.embed_tokens(torch.tensor([[op_id]], device=self.device)).to(self.dtype)
            act = self.vocab.decode_ids([op_id])

        if act.op == "W" and self.cur_pos >= self.rollover_tokens:
            self.reset_session()

        return act

    @torch.no_grad()
    def step_live(self, frame_img: Image.Image, wav_chunk: np.ndarray) -> Action:
        """Full live tick from raw PIL image (256x160) + raw 160ms PCM (3840 samples @ 24kHz)."""
        assert self.mimi is not None
        vis_emb = self.vis_encoder.encode_frame(frame_img)
        aud_feat = self.mimi.encode_chunk(wav_chunk)
        return self.step_from_embeds(vis_emb, aud_feat)
