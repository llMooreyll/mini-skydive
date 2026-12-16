"""Record a high-resolution (2K+), high-FPS (30 FPS) REAL Arch/niri Wayland desktop demo video
with the top status bar cleanly cropped out, 100% English terminal/HUD, and synchronized audio.

Pipeline:
  - Captures cropped region `0,38 1706x1028` (excludes top Waybar) at scale `1.25` (~2132x1284)
  - Uses 2 concurrent `grim` workers feeding a real-time 30 FPS video encoder (`libx264 -preset veryfast`)
    with wall-clock frame pacing (zero disk bloat, exact 1.00x real-time speed)
  - Muxes sample-accurate 24 kHz AAC audio aligned to capture start time
"""

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import soundfile as sf
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_MP4 = PROJECT_DIR / "assets/demo_real_desktop.mp4"
AUDIO_LOG = PROJECT_DIR / "demo_audio_events.json"
SNAP_DIR = PROJECT_DIR / "demo_snapshots"
SR = 24000

# Crop out top Waybar (top 38 logical px) and capture at 1.25x scale (~2132x1285 -> even 2132x1284)
CROP_GEOM = "0,38 1706x1028"
CAPTURE_SCALE = "1.25"
TARGET_FPS = 30


def get_niri_workspaces() -> Tuple[int, int]:
    out = subprocess.check_output(["niri", "msg", "workspaces"], text=True)
    cur = 1
    ws_nums = []
    for line in out.splitlines():
        m = re.match(r"^\s*(\*?)\s*(\d+)\s*$", line)
        if m:
            num = int(m.group(2))
            ws_nums.append(num)
            if m.group(1) == "*":
                cur = num
    return cur, (max(ws_nums) if ws_nums else 4)


def niri_action(*args: str):
    subprocess.run(["niri", "msg", "action", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_ppm(ppm_bytes: bytes) -> Tuple[int, int, memoryview]:
    """Parse binary P6 PPM header and return (width, height, raw_rgb_memoryview)."""
    # Format: P6\n<w> <h>\n255\n<raw rgb>
    idx = 0
    tokens = []
    n = len(ppm_bytes)
    while len(tokens) < 4 and idx < n:
        # skip whitespace & comments
        while idx < n and ppm_bytes[idx] in (9, 10, 13, 32):
            idx += 1
        if idx < n and ppm_bytes[idx] == 35:  # '#'
            while idx < n and ppm_bytes[idx] != 10:
                idx += 1
            continue
        start = idx
        while idx < n and ppm_bytes[idx] not in (9, 10, 13, 32):
            idx += 1
        tokens.append(ppm_bytes[start:idx])
    # Single whitespace byte after maxval ('255')
    data_start = idx + 1
    w, h = int(tokens[1]), int(tokens[2])
    return w, h, memoryview(ppm_bytes)[data_start : data_start + w * h * 3]


def grab_one_ppm() -> Optional[bytes]:
    res = subprocess.run(
        ["grim", "-g", CROP_GEOM, "-s", CAPTURE_SCALE, "-t", "ppm", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if res.returncode == 0 and len(res.stdout) > 64:
        return res.stdout
    return None


class HighFpsDesktopRecorder:
    """2-worker concurrent grim capture feeding a real-time 30 FPS libx264 ffmpeg pipe."""

    def __init__(self, out_video_path: Path, target_fps: int = TARGET_FPS):
        self.out_video_path = out_video_path
        self.target_fps = target_fps
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.latest_rgb: Optional[bytes] = None
        self.latest_seq: int = 0
        self.captured_count: int = 0
        self.written_frames: int = 0
        self.t_start: float = 0.0
        self.width: int = 0
        self.height: int = 0
        self.snaps = {}

        # Probe exact cropped dimensions once
        probe = grab_one_ppm()
        assert probe is not None, "Initial grim probe failed"
        w, h, mv = parse_ppm(probe)
        # Ensure even height/width for yuv420p (crop 1 bottom row if odd)
        self.raw_w, self.raw_h = w, h
        self.width = w - (w % 2)
        self.height = h - (h % 2)
        self.latest_rgb = self._trim_even(mv)

        self.ff_proc = None
        self.workers = []
        self.writer_thread = None

    def _trim_even(self, mv: memoryview) -> bytes:
        if self.width == self.raw_w and self.height == self.raw_h:
            return mv.tobytes()
        arr = np.frombuffer(mv, dtype=np.uint8).reshape(self.raw_h, self.raw_w, 3)
        return arr[: self.height, : self.width, :].tobytes()

    def _capture_worker(self):
        while not self.stop_ev.is_set():
            ppm = grab_one_ppm()
            if ppm is None:
                continue
            _, _, mv = parse_ppm(ppm)
            rgb = self._trim_even(mv)
            with self.lock:
                self.latest_rgb = rgb
                self.latest_seq += 1
                self.captured_count += 1

    def _writer_loop(self):
        period = 1.0 / self.target_fps
        self.t_start = time.monotonic()
        next_t = self.t_start
        while not self.stop_ev.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.005, next_t - now))
                continue
            with self.lock:
                frame = self.latest_rgb
            if frame is not None:
                self.ff_proc.stdin.write(frame)
                self.written_frames += 1
                # Save 2 preview snapshots during active speech/action around t=8.5s and t=14.5s
                el = now - self.t_start
                if "snap1" not in self.snaps and el >= 8.2:
                    self.snaps["snap1"] = frame
                if "snap2" not in self.snaps and el >= 14.2:
                    self.snaps["snap2"] = frame
            next_t += period

    def start(self):
        self.ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "warning",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", str(self.target_fps),
                "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                str(self.out_video_path),
            ],
            stdin=subprocess.PIPE,
        )
        for _ in range(2):
            th = threading.Thread(target=self._capture_worker, daemon=True)
            th.start()
            self.workers.append(th)
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()

    def stop(self) -> float:
        self.stop_ev.set()
        if self.writer_thread is not None:
            self.writer_thread.join(timeout=3.0)
        for th in self.workers:
            th.join(timeout=2.0)
        if self.ff_proc is not None:
            self.ff_proc.stdin.close()
            self.ff_proc.wait()
        return self.written_frames / self.target_fps


def main():
    SNAP_DIR.mkdir(exist_ok=True)
    if AUDIO_LOG.exists():
        AUDIO_LOG.unlink()

    # 100% English terminal entry script
    term_script = PROJECT_DIR / "real_term_entry.sh"
    term_script.write_text(
        "#!/usr/bin/env bash\n"
        f"cd {PROJECT_DIR}\n"
        "clear\n"
        "printf '\\033[1;32muser@linux\\033[0m:\\033[1;34m~/mini-skydive\\033[0m$ '\n"
        "sleep 0.35\n"
        "cmd='./run_live.sh --demo-autoplay'\n"
        "for (( i=0; i<${#cmd}; i++ )); do\n"
        "  printf '%s' \"${cmd:$i:1}\"\n"
        "  sleep 0.025\n"
        "done\n"
        "printf '\\n'\n"
        "sleep 0.2\n"
        f"./run_live.sh --demo-autoplay --audio-log {AUDIO_LOG}\n"
        "sleep 0.5\n",
        encoding="utf-8",
    )
    os.chmod(term_script, 0o755)

    orig_ws, empty_ws = get_niri_workspaces()
    print(f"niri workspaces: current={orig_ws}, switching to clean workspace={empty_ws}...", flush=True)

    tmp_v = PROJECT_DIR / "real_hd_tmp.v.mp4"
    tmp_wav = PROJECT_DIR / "real_hd_tmp.wav"
    tmp_a = PROJECT_DIR / "real_hd_tmp.a.m4a"
    rec = None
    ghostty_proc = None
    total_dur = 0.0
    try:
        # Switch to empty workspace FIRST and wait for slide animation to finish BEFORE probing/capturing!
        niri_action("focus-workspace", str(empty_ws))
        time.sleep(0.65)

        rec = HighFpsDesktopRecorder(tmp_v, target_fps=TARGET_FPS)
        print(f"Capture geometry: {CROP_GEOM} @ scale {CAPTURE_SCALE} -> {rec.width}x{rec.height} @ {TARGET_FPS} FPS", flush=True)
        rec.start()
        time.sleep(0.3)

        ghostty_proc = subprocess.Popen(
            [
                "ghostty",
                "--title=Mini-Skydive Terminal",
                "--font-size=11",
                "-e",
                str(term_script),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        time.sleep(0.75)
        niri_action("set-column-width", "45%")

        def position_pygame():
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                try:
                    wout = subprocess.check_output(["niri", "msg", "windows"], text=True)
                    if "Mini-Skydive Live" in wout:
                        time.sleep(0.15)
                        niri_action("toggle-window-floating")
                        time.sleep(0.1)
                        niri_action("set-column-width", "53%")
                        return
                except Exception:
                    pass
                time.sleep(0.15)

        threading.Thread(target=position_pygame, daemon=True).start()

        ghostty_proc.wait(timeout=90)
        time.sleep(0.35)
    finally:
        total_dur = rec.stop()
        if ghostty_proc is not None and ghostty_proc.poll() is None:
            ghostty_proc.terminate()
        niri_action("focus-workspace", str(orig_ws))
        if term_script.exists():
            term_script.unlink()

    actual_cap_fps = rec.captured_count / max(0.1, total_dur)
    print(
        f"Recorded {rec.written_frames} frames ({total_dur:.2f}s @ {TARGET_FPS} FPS, "
        f"live grim throughput={actual_cap_fps:.1f} FPS, res={rec.width}x{rec.height})",
        flush=True,
    )

    for k, rgb in rec.snaps.items():
        Image.frombytes("RGB", (rec.width, rec.height), rgb).save(SNAP_DIR / f"real_hd_{k}.png")

    # Build sample-accurate 24 kHz audio track aligned to rec.t_start
    n_samples = int(round(total_dur * SR))
    audio_track = np.zeros(n_samples, dtype=np.float32)
    if AUDIO_LOG.exists():
        events = json.loads(AUDIO_LOG.read_text(encoding="utf-8"))
        print(f"Muxing {len(events)} synchronized voice events...", flush=True)
        for ev in events:
            rel_s = ev["wall_t"] - rec.t_start
            start_idx = max(0, int(round(rel_s * SR)))
            wav, _ = sf.read(ev["wav_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            cur = float(np.sqrt(np.mean(wav * wav) + 1e-10))
            if cur > 1e-5:
                wav = wav * (0.14 / cur)
            wav = np.clip(wav, -0.92, 0.92)
            end_idx = min(n_samples, start_idx + len(wav))
            if end_idx > start_idx:
                audio_track[start_idx:end_idx] += wav[: end_idx - start_idx]
        audio_track = np.clip(audio_track, -0.95, 0.95)
    sf.write(tmp_wav, audio_track, SR, subtype="PCM_16")

    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(tmp_wav), "-c:a", "aac", "-b:a", "128k",
            str(tmp_a),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(tmp_v), "-i", str(tmp_a),
            "-c", "copy", "-movflags", "+faststart",
            str(OUT_MP4),
        ], check=True)
    finally:
        for p in (tmp_v, tmp_wav, tmp_a, AUDIO_LOG):
            if p.exists():
                p.unlink()

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS! Wrote {OUT_MP4} ({total_dur:.2f}s, {size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
