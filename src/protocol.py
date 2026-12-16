"""Protocol v2 for Mini-Skydive (Route B):
1:1 ViT-patch-aligned 8x5 grid + 1-token relative movement (U/D/L/R) for fast, accurate grounding.

Every 160 ms Tick (6.25 Hz):
  Input embeddings:
    [tick_embed (1)] + [vis_embeds (40 = 8x5 patches)] + [aud_embeds (2)] + [act_embed (1)]
  Output atomic action tokens (deterministic length from opcode):
    - 'W'          : Wait / NO_OP (1 token)
    - 'U','D','L','R' : Move cursor 1 cell Up/Down/Left/Right on 8x5 grid (1 token each!)
    - 'C'          : Click current cursor cell (1 token)
    - 'A'          : Abort current intent & clear overlay (1 token)
    - 'O' x y      : Draw Skydive overlay ring at cell (x in 0..7, y in 0..4) (3 tokens)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

IMG_W = 256
IMG_H = 160
GRID_W = 8    # Exact 1:1 alignment with Qwen3.5 ViT merged patches (256 / 32 = 8)
GRID_H = 5    # Exact 1:1 alignment with Qwen3.5 ViT merged patches (160 / 32 = 5)
CELL_W = IMG_W // GRID_W  # 32 px
CELL_H = IMG_H // GRID_H  # 32 px

TICK_MS = 160
TICK_HZ = 1000.0 / TICK_MS  # 6.25 Hz
AUDIO_SR = 24000
AUDIO_CHUNK_SAMPLES = int(AUDIO_SR * TICK_MS / 1000)  # 3840 samples = 2 Mimi frames (80ms each)
MIMI_FRAMES_PER_TICK = 2

OPCODES = ("W", "U", "D", "L", "R", "C", "A", "O")
MOVE_OPCODES = ("U", "D", "L", "R")
COORD_OPCODES = ("O",)
X_CHARS = tuple(str(i) for i in range(GRID_W))  # '0'..'7'
Y_CHARS = tuple(str(i) for i in range(GRID_H))  # '0'..'4'


@dataclass(frozen=True)
class Action:
    op: str
    x: Optional[int] = None
    y: Optional[int] = None

    def to_tokens(self) -> List[str]:
        if self.op in COORD_OPCODES:
            assert self.x is not None and self.y is not None
            x = max(0, min(GRID_W - 1, int(self.x)))
            y = max(0, min(GRID_H - 1, int(self.y)))
            return [self.op, X_CHARS[x], Y_CHARS[y]]
        return [self.op]

    def __str__(self) -> str:
        if self.op in COORD_OPCODES:
            return f"{self.op}({self.x},{self.y})"
        return self.op


WAIT = Action("W")
UP = Action("U")
DOWN = Action("D")
LEFT = Action("L")
RIGHT = Action("R")
CLICK = Action("C")
ABORT = Action("A")


def overlay(x: int, y: int) -> Action:
    return Action("O", x, y)


class ActionVocab:
    """Maps protocol action symbols to guaranteed single-token IDs in Qwen tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.sym_to_id = {}
        self.id_to_sym = {}

        all_syms = list(OPCODES) + list(X_CHARS) + list(Y_CHARS)
        for s in dict.fromkeys(all_syms):
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Symbol {s!r} did not tokenize to 1 token: {ids}")
            tid = ids[0]
            self.sym_to_id[s] = tid
            self.id_to_sym[tid] = s

        self.opcode_ids = [self.sym_to_id[s] for s in OPCODES]
        self.x_ids = [self.sym_to_id[s] for s in X_CHARS]
        self.y_ids = [self.sym_to_id[s] for s in Y_CHARS]
        self.wait_id = self.sym_to_id["W"]
        self.coord_opcode_ids = {self.sym_to_id[s] for s in COORD_OPCODES}

    def encode_action(self, action: Action) -> List[int]:
        return [self.sym_to_id[s] for s in action.to_tokens()]

    def decode_ids(self, token_ids: List[int]) -> Action:
        if not token_ids:
            return WAIT
        op = self.id_to_sym.get(token_ids[0], "W")
        if op in COORD_OPCODES and len(token_ids) >= 3:
            xs = self.id_to_sym.get(token_ids[1], "0")
            ys = self.id_to_sym.get(token_ids[2], "0")
            x = int(xs) if xs in X_CHARS else 0
            y = int(ys) if ys in Y_CHARS else 0
            return Action(op, x, y)
        return Action(op)


def grid_to_px(gx: int, gy: int) -> Tuple[int, int]:
    """Center pixel of 32x32 ViT-aligned grid cell (gx, gy) in 256x160 space."""
    return gx * CELL_W + CELL_W // 2, gy * CELL_H + CELL_H // 2
