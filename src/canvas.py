"""High-contrast 256x160 virtual desktop canvas aligned 1:1 with Qwen3.5's 8x5 ViT patches (32x32 px/cell).

Renders:
- 4 bold full-patch colored buttons (red, blue, green, yellow) on an 8x5 grid
- High-visibility full-patch cursor frame + arrow so frozen ViT sees cursor position clearly
- Click loading animation (4 ticks = 640 ms) -> completed checkmark flash
- Bright cyan/magenta Skydive overlay ring
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from src.protocol import CELL_H, CELL_W, GRID_H, GRID_W, IMG_H, IMG_W, Action

COLORS = {
    "red": (235, 55, 55),
    "blue": (50, 125, 250),
    "green": (45, 200, 95),
    "yellow": (245, 200, 35),
}
COLOR_NAMES = ("red", "blue", "green", "yellow")
LOADING_TICKS = 4  # 4 * 160ms = 640ms


@dataclass
class Button:
    color: str
    gx: int  # 0..7
    gy: int  # 0..4
    loading_remaining: int = 0
    done_ticks: int = 0

    def contains_grid(self, x: int, y: int) -> bool:
        return x == self.gx and y == self.gy


@dataclass
class CanvasState:
    buttons: Dict[str, Button] = field(default_factory=dict)
    cursor_x: int = 3
    cursor_y: int = 2
    overlay_pos: Optional[Tuple[int, int]] = None
    last_status: str = "idle"

    @classmethod
    def random(cls, rng: np.random.Generator) -> "CanvasState":
        """Spawn 4 colored buttons on distinct cells of the 8x5 grid and a random cursor."""
        cells = [(x, y) for x in range(GRID_W) for y in range(GRID_H)]
        chosen_idx = rng.choice(len(cells), size=len(COLOR_NAMES) + 1, replace=False)
        buttons: Dict[str, Button] = {}
        for i, cname in enumerate(COLOR_NAMES):
            gx, gy = cells[int(chosen_idx[i])]
            buttons[cname] = Button(color=cname, gx=gx, gy=gy)
        cx, cy = cells[int(chosen_idx[-1])]
        return cls(buttons=buttons, cursor_x=cx, cursor_y=cy)

    def step_physics(self):
        for btn in self.buttons.values():
            if btn.loading_remaining > 0:
                btn.loading_remaining -= 1
                if btn.loading_remaining == 0:
                    btn.done_ticks = 6
            elif btn.done_ticks > 0:
                btn.done_ticks -= 1

    def apply_action(self, act: Action):
        if act.op == "W":
            self.last_status = "idle"
        elif act.op == "U":
            self.cursor_y = max(0, self.cursor_y - 1)
            self.last_status = "acting"
        elif act.op == "D":
            self.cursor_y = min(GRID_H - 1, self.cursor_y + 1)
            self.last_status = "acting"
        elif act.op == "L":
            self.cursor_x = max(0, self.cursor_x - 1)
            self.last_status = "acting"
        elif act.op == "R":
            self.cursor_x = min(GRID_W - 1, self.cursor_x + 1)
            self.last_status = "acting"
        elif act.op == "O" and act.x is not None and act.y is not None:
            self.overlay_pos = (
                max(0, min(GRID_W - 1, act.x)),
                max(0, min(GRID_H - 1, act.y)),
            )
            self.last_status = "acting"
        elif act.op == "C":
            self.last_status = "clicked"
            for btn in self.buttons.values():
                if btn.contains_grid(self.cursor_x, self.cursor_y) and btn.loading_remaining == 0:
                    btn.loading_remaining = LOADING_TICKS
                    btn.done_ticks = 0
                    break
        elif act.op == "A":
            self.overlay_pos = None
            self.last_status = "aborted"

    def render(self) -> Image.Image:
        """Render crisp 256x160 RGB image where every button/cursor fills its 32x32 ViT patch cleanly."""
        img = Image.new("RGB", (IMG_W, IMG_H), (20, 24, 32))
        draw = ImageDraw.Draw(img)

        # Clean cell grid lines aligned with 32x32 ViT patches
        for gx in range(1, GRID_W):
            draw.line([(gx * CELL_W, 0), (gx * CELL_W, IMG_H)], fill=(38, 44, 58), width=1)
        for gy in range(1, GRID_H):
            draw.line([(0, gy * CELL_H), (IMG_W, gy * CELL_H)], fill=(38, 44, 58), width=1)

        # Draw full-patch colored buttons (28x28 inside 32x32 cell)
        for btn in self.buttons.values():
            x0 = btn.gx * CELL_W + 2
            y0 = btn.gy * CELL_H + 2
            x1 = x0 + CELL_W - 5
            y1 = y0 + CELL_H - 5
            base_col = COLORS[btn.color]
            draw.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=base_col, outline=(235, 240, 250), width=2)

            if btn.loading_remaining > 0:
                prog = (LOADING_TICKS - btn.loading_remaining + 1) / LOADING_TICKS
                draw.rectangle([x0 + 3, y1 - 8, x1 - 3, y1 - 3], fill=(15, 18, 24))
                bar_w = int((x1 - x0 - 6) * prog)
                draw.rectangle([x0 + 3, y1 - 8, x0 + 3 + bar_w, y1 - 3], fill=(255, 255, 255))
            elif btn.done_ticks > 0:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                draw.line([(cx - 6, cy), (cx - 1, cy + 5), (cx + 7, cy - 5)], fill=(255, 255, 255), width=3)

        # Draw Overlay ring (bright cyan thick box/ring around full patch)
        if self.overlay_pos is not None:
            ox, oy = self.overlay_pos
            x0 = ox * CELL_W + 1
            y0 = oy * CELL_H + 1
            x1 = x0 + CELL_W - 3
            y1 = y0 + CELL_H - 3
            draw.ellipse([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(0, 245, 255), width=3)
            draw.ellipse([x0 + 2, y0 + 2, x1 - 2, y1 - 2], outline=(255, 60, 220), width=2)

        # Draw high-visibility full-patch cursor (bright white frame + solid arrow so ViT patch lights up!)
        cx0 = self.cursor_x * CELL_W + 1
        cy0 = self.cursor_y * CELL_H + 1
        cx1 = cx0 + CELL_W - 3
        cy1 = cy0 + CELL_H - 3
        draw.rectangle([cx0, cy0, cx1, cy1], outline=(255, 255, 255), width=3)
        mx, my = cx0 + 7, cy0 + 5
        poly = [(mx, my), (mx, my + 19), (mx + 6, my + 14), (mx + 11, my + 20), (mx + 14, my + 17), (mx + 9, my + 12), (mx + 16, my + 12)]
        draw.polygon(poly, fill=(255, 255, 255), outline=(0, 0, 0))

        return img
