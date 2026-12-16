"""Step 5: Live Interactive Mini-Skydive Demo (Real Microphone + 6.25 Hz Streaming Loop + Instant Override).

Controls:
  - Speak naturally into your microphone (e.g. "点红的", "圈蓝的", "停", "不对换绿的", "帮我点一下那个...黄的")
  - Move physical mouse inside window OR press [ESC] : 0ms Hardware Preemption (USER OVERRIDE)
  - [SPACE] : Resume AI control (and reset streaming session)
  - [R]     : Randomize button positions on the fly
  - [C]     : Clear overlay / reset session
  - [Q]     : Quit
"""

import argparse
import json
import math
import os
import queue
import subprocess
import threading
import time
import warnings
from collections import deque
from pathlib import Path
import numpy as np
import pygame
import soundfile as sf
import torch

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from src.canvas import COLOR_NAMES, CanvasState
from src.model import MiniSkydiveRunner
from src.paths import AUDIO_CLIPS_DIR, CKPT_DIR, MANIFEST_PATH
from src.protocol import (
    AUDIO_CHUNK_SAMPLES,
    AUDIO_SR,
    CELL_H,
    CELL_W,
    GRID_H,
    GRID_W,
    IMG_H,
    IMG_W,
    TICK_MS,
    Action,
)

REAL_MIC_DIR = AUDIO_CLIPS_DIR / "user_real_mic"
SCALE = 4
WIN_W = IMG_W * SCALE      # 1024
CANVAS_H = IMG_H * SCALE   # 640
HUD_H = 140
WIN_H = CANVAS_H + HUD_H   # 780

TEST_KEY_CLIPS = {
    pygame.K_1: ("click_red__r0__t0.wav", "click_red"),
    pygame.K_2: ("click_blue__r1__t0.wav", "click_blue"),
    pygame.K_3: ("circle_green__r6__t0.wav", "circle_green"),
    pygame.K_4: ("abort__r13__t0.wav", "abort"),
    pygame.K_5: ("switch_blue__r16__t0.wav", "switch_blue"),
}


class PipeWireMicReader(threading.Thread):
    """Continuously streams 24 kHz mono raw little-endian float32 160ms PCM chunks from PipeWire."""

    def __init__(self, out_queue: queue.Queue):
        super().__init__(daemon=True)
        self.out_queue = out_queue
        self.stop_ev = threading.Event()
        self.latest_rms = 0.0
        self.proc = None

    def run(self):
        # IMPORTANT: --raw is required! Without --raw, pw-record writes big-endian .snd AU format.
        cmd = [
            "pw-record",
            "--raw",
            "--format=f32",
            f"--rate={AUDIO_SR}",
            "--channels=1",
            "-",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        n_bytes = AUDIO_CHUNK_SAMPLES * 4  # float32 = 4 bytes
        buf = bytearray()
        try:
            while not self.stop_ev.is_set():
                data = self.proc.stdout.read(n_bytes - len(buf))
                if not data:
                    break
                buf.extend(data)
                if len(buf) >= n_bytes:
                    chunk = np.frombuffer(bytes(buf[:n_bytes]), dtype=np.float32).copy()
                    del buf[:n_bytes]
                    chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
                    # Remove DC offset common on USB mono mics
                    chunk = chunk - float(np.mean(chunk))
                    self.latest_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
                    while self.out_queue.qsize() >= 3:
                        try:
                            self.out_queue.get_nowait()
                        except queue.Empty:
                            break
                    self.out_queue.put(chunk)
        finally:
            if self.proc is not None:
                self.proc.terminate()

    def stop(self):
        self.stop_ev.set()
        if self.proc is not None:
            self.proc.terminate()


def run_demo_autoplay(runner: MiniSkydiveRunner, audio_log_path: str | None = None):
    """Run one continuous unbroken 6.25 Hz live session on a single map (2 tasks, no KV reset),
    using the exact normal live UI and a 60 FPS real-time instantaneous MIC level meter."""
    from src.synth_episodes import MANIFEST_PATH, ClipBank

    bank = ClipBank(MANIFEST_PATH)
    speaker_pref = "edge_zh-CN-YunxiNeural_+0%"

    def pick_clip(intent: str) -> dict:
        pool = bank.by_intent_source.get((intent, "edge")) or bank.by_intent[intent]
        same = [e for e in pool if e["speaker"] == speaker_pref]
        return same[0] if same else pool[0]

    def load_norm_wav(clip: dict, target_rms: float = 0.095) -> np.ndarray:
        wav = bank.load_wav(clip["path"]).astype(np.float32).copy()
        cur = float(np.sqrt(np.mean(wav * wav) + 1e-10))
        if cur > 1e-5:
            wav = wav * (target_rms / cur)
        return np.clip(wav, -0.92, 0.92)

    def make_bg(n_samples: int) -> np.ndarray:
        if bank.real_noise is not None and len(bank.real_noise) > 1024:
            rn = bank.real_noise
            reps = int(math.ceil(n_samples / len(rn))) + 1
            return (np.tile(rn, reps)[:n_samples].copy() * 0.25).astype(np.float32)
        return np.random.default_rng(0).normal(0.0, 0.002, size=n_samples).astype(np.float32)

    # Exact single map (seed=2016): red=(2,3), blue=(5,0), green=(4,4), yellow=(1,2), start=(7,2)
    rng = np.random.default_rng(2016)
    base_state = CanvasState.random(rng)
    state = CanvasState(
        buttons={k: type(v)(v.color, v.gx, v.gy) for k, v in base_state.buttons.items()},
        cursor_x=7,
        cursor_y=2,
    )

    T = 66  # 10.56s continuous unbroken session
    track = make_bg(T * AUDIO_CHUNK_SAMPLES)

    # Task 1 (Direct command): "点黄的" at tick 6
    c_t1 = pick_clip("click_yellow")
    w1 = load_norm_wav(c_t1)
    p1 = 6 * AUDIO_CHUNK_SAMPLES
    track[p1 : p1 + len(w1)] += w1

    # Task 2 (Mid-course switch on the same map, same KV cache): "点绿的" at tick 32 -> "不对换蓝的" mid-flight
    c_t2a = pick_clip("click_green")
    w2a = load_norm_wav(c_t2a)
    p2a = 32 * AUDIO_CHUNK_SAMPLES
    track[p2a : p2a + len(w2a)] += w2a
    t2a_end = int(math.ceil((p2a + len(w2a)) / AUDIO_CHUNK_SAMPLES))

    c_t2b = pick_clip("switch_blue")
    w2b = load_norm_wav(c_t2b)
    sw_ticks = max(4, int(math.ceil(len(w2b) / AUDIO_CHUNK_SAMPLES)))
    p2b = max(p2a + len(w2a) + int(0.05 * AUDIO_SR), (t2a_end + 3 - sw_ticks) * AUDIO_CHUNK_SAMPLES)
    track[p2b : p2b + len(w2b)] += w2b
    track = np.clip(track, -0.95, 0.95)

    triggers = [
        (p1, c_t1["path"]),
        (p2a, c_t2a["path"]),
        (p2b, c_t2b["path"]),
    ]

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Mini-Skydive Live (Qwen3.5-0.8B-Base + kyutai/mimi @ 6.25 Hz)")
    font = pygame.font.SysFont("monospace", 18)
    font_big = pygame.font.SysFont("monospace", 22, bold=True)

    audio_events = []
    history = deque(maxlen=26)
    runner.reset_session()

    # Wait briefly for tiling before starting the 6.25 Hz clock
    time.sleep(0.8)

    last_latency_ms = 0.0
    mic_gain = 2.0
    tick_interval = TICK_MS / 1000.0
    session_t0 = time.monotonic()
    next_tick_wall = session_t0
    triggered = set()

    def draw_normal_ui(cur_tick: int, inst_rms: float):
        pil_img = state.render()
        surf = pygame.image.frombytes(pil_img.tobytes(), pil_img.size, "RGB")
        screen.blit(pygame.transform.scale(surf, (WIN_W, CANVAS_H)), (0, 0))

        pygame.draw.rect(screen, (18, 20, 26), (0, CANVAS_H, WIN_W, HUD_H))
        pygame.draw.line(screen, (60, 68, 86), (0, CANVAS_H), (WIN_W, CANVAS_H), 2)

        status_txt = (
            f"AI LIVE 6.25Hz | Tick #{cur_tick:04d} | Latency: {last_latency_ms:5.1f} ms / {TICK_MS} ms | "
            f"KV: {runner.cur_pos:4d}/{runner.rollover_tokens}"
        )
        screen.blit(font_big.render(status_txt, True, (90, 235, 145)), (16, CANVAS_H + 10))

        # True real-time instantaneous MIC level bar (smoothly tracks actual audio amplitude at 60 FPS)
        rms_norm = min(1.0, (max(0.0, inst_rms) / 0.16) ** 0.72)
        screen.blit(font.render(f"MIC({mic_gain:.1f}x):", True, (180, 190, 210)), (16, CANVAS_H + 46))
        pygame.draw.rect(screen, (36, 42, 54), (125, CANVAS_H + 48, 190, 16))
        bar_col = (70, 220, 120) if rms_norm < 0.72 else (250, 190, 60)
        pygame.draw.rect(screen, bar_col, (125, CANVAS_H + 48, int(190 * rms_norm), 16))

        hint = "[Mouse/ESC]: Takeover  [SPACE]: AI Resume  [+/-]: Gain  [R]: Shuffle  [Q]: Quit"
        screen.blit(font.render(hint, True, (145, 155, 175)), (330, CANVAS_H + 46))

        stream_str = "ACT: " + " ".join(history)
        screen.blit(font.render(stream_str[-92:], True, (220, 230, 245)), (16, CANVAS_H + 80))

        cmds_str = "Voice cmds: click/circle red|blue|green|yellow  |  stop  |  switch to <color>"
        screen.blit(font.render(cmds_str, True, (130, 165, 210)), (16, CANVAS_H + 108))
        pygame.display.flip()

    def get_instant_rms(wall_now: float) -> float:
        sample_idx = int((wall_now - session_t0) * AUDIO_SR)
        win = int(0.04 * AUDIO_SR)  # 40ms real-time sliding window
        s0 = max(0, min(len(track) - 1, sample_idx - win))
        s1 = max(s0 + 1, min(len(track), sample_idx))
        seg = track[s0:s1]
        return float(np.sqrt(np.mean(seg * seg) + 1e-12))

    try:
        for t in range(T):
            # Render at ~60 FPS between ticks so the MIC meter bounces smoothly in real time
            while True:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_q):
                        return
                now_wall = time.monotonic()
                cur_sample = int((now_wall - session_t0) * AUDIO_SR)
                for idx_tr, (trig_sample, wav_p) in enumerate(triggers):
                    if idx_tr not in triggered and cur_sample >= trig_sample:
                        triggered.add(idx_tr)
                        audio_events.append({"wall_t": now_wall, "wav_path": wav_p, "target_rms": 0.095})
                        subprocess.Popen(["pw-play", wav_p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                draw_normal_ui(t, get_instant_rms(now_wall))
                rem = next_tick_wall - now_wall
                if rem <= 0:
                    break
                time.sleep(min(0.016, rem))

            if t > 0:
                state.step_physics()
            chunk = track[t * AUDIO_CHUNK_SAMPLES : (t + 1) * AUDIO_CHUNK_SAMPLES]

            t0 = time.perf_counter()
            act = runner.step_live(state.render(), chunk)
            torch.cuda.synchronize()
            last_latency_ms = (time.perf_counter() - t0) * 1000.0
            state.apply_action(act)
            history.append(str(act))

            if act.op != "W":
                print(
                    f"  [t={t*0.16:5.2f}s | Tick #{t:03d}] ACT={act} -> cursor=({state.cursor_x},{state.cursor_y}) | {last_latency_ms:.1f} ms",
                    flush=True,
                )

            draw_normal_ui(t + 1, get_instant_rms(time.monotonic()))
            next_tick_wall += tick_interval

        # Hold final frame smoothly for 0.8s
        hold_end = time.monotonic() + 0.8
        while time.monotonic() < hold_end:
            draw_normal_ui(T, get_instant_rms(time.monotonic()))
            time.sleep(0.016)
    finally:
        if audio_log_path:
            Path(audio_log_path).write_text(json.dumps(audio_events, ensure_ascii=False, indent=2), encoding="utf-8")
        pygame.quit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-autoplay", action="store_true", help="Auto-play 2 real-time closed-loop scenarios")
    parser.add_argument("--audio-log", type=str, default=None, help="Optional JSON path to record exact wall-clock audio timestamps")
    args = parser.parse_args()

    print("Loading Mini-Skydive live engine (Qwen3.5-0.8B-Base LoRA + kyutai/mimi)...", flush=True)
    device = torch.device("cuda")
    runner = MiniSkydiveRunner(CKPT_DIR, device=device, load_mimi=True, rollover_tokens=3600)

    # Warmup CUDA kernels once
    rng = np.random.default_rng()
    state = CanvasState.random(rng)
    _ = runner.step_live(state.render(), np.zeros(AUDIO_CHUNK_SAMPLES, dtype=np.float32))
    runner.reset_session()

    if args.demo_autoplay:
        print("Engine ready! Starting real-time 6.25 Hz streaming loop...", flush=True)
        run_demo_autoplay(runner, audio_log_path=args.audio_log)
        return

    print("Engine ready! Starting PipeWire mic & Pygame window...", flush=True)

    audio_q: queue.Queue = queue.Queue()
    mic = PipeWireMicReader(audio_q)
    mic.start()

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Mini-Skydive Live (Qwen3.5-0.8B-Base + kyutai/mimi @ 6.25 Hz)")
    font = pygame.font.SysFont("monospace", 18)
    font_big = pygame.font.SysFont("monospace", 22, bold=True)
    clock = pygame.time.Clock()

    ai_active = True
    override_reason = ""
    last_latency_ms = 0.0
    tick_count = 0
    history = deque(maxlen=26)
    last_mouse_pos = None
    injected_chunks: deque = deque()
    mic_gain = 2.0  # Adjustable via +/- keys to match training loudness (~0.5-0.8 peak)

    def win_pos_to_grid(pos):
        gx = max(0, min(GRID_W - 1, pos[0] // (CELL_W * SCALE)))
        gy = max(0, min(GRID_H - 1, pos[1] // (CELL_H * SCALE)))
        return gx, gy

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False
                    elif event.key == pygame.K_ESCAPE:
                        ai_active = False
                        override_reason = "ESC OVERRIDE (move/click freely, SPACE to resume AI)"
                        state.apply_action(Action("A"))
                        history.append("[OVR]")
                    elif event.key == pygame.K_SPACE:
                        ai_active = True
                        override_reason = ""
                        runner.reset_session()
                        history.append("[AI-ON]")
                    elif event.key == pygame.K_r:
                        state = CanvasState.random(rng)
                        runner.reset_session()
                        history.append("[SHUF]")
                    elif event.key == pygame.K_c:
                        state.overlay_pos = None
                        runner.reset_session()
                        history.append("[CLR]")
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                        mic_gain = min(10.0, round(mic_gain + 0.5, 1))
                    elif event.key == pygame.K_MINUS:
                        mic_gain = max(0.5, round(mic_gain - 0.5, 1))
                    elif event.key in TEST_KEY_CLIPS:
                        fname, tag = TEST_KEY_CLIPS[event.key]
                        fpath = REAL_MIC_DIR / fname
                        if not fpath.exists() and MANIFEST_PATH.exists():
                            manifest_items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
                            match = next((e["path"] for e in manifest_items if e.get("intent") == tag), None)
                            if match:
                                fpath = Path(match)
                        if fpath.exists():
                            if not ai_active:
                                ai_active = True
                                override_reason = ""
                                runner.reset_session()
                            wav, _ = sf.read(fpath, dtype="float32")
                            if wav.ndim > 1:
                                wav = wav.mean(axis=-1)
                            # Normalize RMS to ~0.09 (sweet spot of training distribution)
                            cur_rms = float(np.sqrt(np.mean(wav * wav) + 1e-10))
                            if cur_rms > 1e-4:
                                wav = np.clip(wav * (0.09 / cur_rms), -0.95, 0.95)
                            pad = (-len(wav)) % AUDIO_CHUNK_SAMPLES
                            if pad:
                                wav = np.pad(wav, (0, pad))
                            for i in range(0, len(wav), AUDIO_CHUNK_SAMPLES):
                                injected_chunks.append(wav[i : i + AUDIO_CHUNK_SAMPLES])
                            history.append(f"[{tag}]")
                elif event.type == pygame.MOUSEMOTION:
                    if event.pos[1] < CANVAS_H:
                        if last_mouse_pos is not None:
                            dx = abs(event.pos[0] - last_mouse_pos[0])
                            dy = abs(event.pos[1] - last_mouse_pos[1])
                            if ai_active and (dx + dy) > 12:
                                ai_active = False
                                override_reason = "USER MOUSE TAKEOVER (SPACE to hand back to AI)"
                                state.apply_action(Action("A"))
                                history.append("[USER-OVR]")
                        if not ai_active:
                            # User directly controls the virtual canvas cursor during override!
                            gx, gy = win_pos_to_grid(event.pos)
                            state.cursor_x, state.cursor_y = gx, gy
                    last_mouse_pos = event.pos
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if event.pos[1] < CANVAS_H:
                        if ai_active:
                            ai_active = False
                            override_reason = "USER CLICK TAKEOVER (SPACE to hand back to AI)"
                            state.apply_action(Action("A"))
                            history.append("[USER-OVR]")
                        gx, gy = win_pos_to_grid(event.pos)
                        state.cursor_x, state.cursor_y = gx, gy
                        state.apply_action(Action("C"))
                        history.append(f"[U-C({gx},{gy})]")

            # Process one 160ms audio+video tick whenever a fresh mic chunk arrives
            try:
                raw_mic = audio_q.get_nowait()
                if injected_chunks:
                    # Clean test clip injection (isolated from mic room noise for crisp A/B testing)
                    wav_chunk = injected_chunks.popleft()
                    display_rms = float(np.sqrt(np.mean(wav_chunk * wav_chunk) + 1e-12))
                else:
                    # Soft AGC: keep quiet room noise untouched, lift real speech into optimal [0.05..0.14] RMS range
                    raw_rms = float(np.sqrt(np.mean(raw_mic * raw_mic) + 1e-12))
                    if raw_rms > 0.012:
                        auto_gain = min(6.0, max(mic_gain, 0.085 / raw_rms))
                        wav_chunk = np.clip(raw_mic * auto_gain, -0.95, 0.95)
                    else:
                        wav_chunk = np.clip(raw_mic * mic_gain, -0.95, 0.95)
                    display_rms = float(np.sqrt(np.mean(wav_chunk * wav_chunk) + 1e-12))
                tick_count += 1
                state.step_physics()

                if ai_active:
                    frame = state.render()
                    t0 = time.perf_counter()
                    act = runner.step_live(frame, wav_chunk)
                    torch.cuda.synchronize()
                    last_latency_ms = (time.perf_counter() - t0) * 1000.0
                    state.apply_action(act)
                    history.append(str(act))
            except queue.Empty:
                display_rms = min(1.0, mic.latest_rms * mic_gain)

            # Render canvas (4x nearest/smooth scale)
            pil_img = state.render()
            surf = pygame.image.fromstring(pil_img.tobytes(), pil_img.size, "RGB")
            scaled = pygame.transform.scale(surf, (WIN_W, CANVAS_H))
            screen.blit(scaled, (0, 0))

            # Draw HUD background
            pygame.draw.rect(screen, (18, 20, 26), (0, CANVAS_H, WIN_W, HUD_H))
            pygame.draw.line(screen, (60, 68, 86), (0, CANVAS_H), (WIN_W, CANVAS_H), 2)

            # Status header
            status_txt = (
                f"AI LIVE 6.25Hz | Tick #{tick_count:04d} | Latency: {last_latency_ms:5.1f} ms / {TICK_MS} ms | "
                f"KV: {runner.cur_pos:4d}/{runner.rollover_tokens}"
                if ai_active
                else f"USER CONTROL — {override_reason}"
            )
            st_col = (90, 235, 145) if ai_active else (250, 120, 95)
            screen.blit(font_big.render(status_txt, True, st_col), (16, CANVAS_H + 10))

            # Live Mic RMS bar (log-like sensitivity so quiet room stays low and speech fills ~50-80%)
            rms_norm = min(1.0, display_rms * 3.5)
            screen.blit(font.render(f"MIC({mic_gain:.1f}x):", True, (180, 190, 210)), (16, CANVAS_H + 46))
            pygame.draw.rect(screen, (36, 42, 54), (125, CANVAS_H + 48, 190, 16))
            bar_col = (70, 220, 120) if rms_norm < 0.75 else (250, 190, 60)
            pygame.draw.rect(screen, bar_col, (125, CANVAS_H + 48, int(190 * rms_norm), 16))

            # Controls hint
            hint = "[Mouse/ESC]: Takeover  [SPACE]: AI Resume  [+/-]: Gain  [R]: Shuffle  [Q]: Quit"
            screen.blit(font.render(hint, True, (145, 155, 175)), (330, CANVAS_H + 46))

            # Scrolling atomic action stream
            stream_str = "ACT: " + " ".join(history)
            screen.blit(font.render(stream_str[-92:], True, (220, 230, 245)), (16, CANVAS_H + 80))

            cmds_str = "Speak into MIC or press [1]click_red [2]click_blue [3]circle_green [4]abort [5]switch_blue"
            screen.blit(font.render(cmds_str, True, (130, 165, 210)), (16, CANVAS_H + 108))

            pygame.display.flip()
            clock.tick(60)
    finally:
        mic.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
