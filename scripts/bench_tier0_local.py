"""Local Tier 0 CPU perception & control-guard benchmark across the 4 sample games."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation, ToolSpec  # noqa: E402
from src.control_loop import (  # noqa: E402
    clear_dangling_holds,
    early_start_probe,
    should_skip_active_program,
)
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402
from src.protocol_guard import WatchdogRunner, detect_new_game  # noqa: E402


class Agent:
    """Tier 0 smoke-test agent measuring per-step CPU latency and crop detection."""

    def __init__(self) -> None:
        self._watchdog = WatchdogRunner(timeout_s=65.0)
        self._cropper = CanvasCropper()
        self._telemetry = FrameTelemetry()
        self._prev_elapsed_s: float | None = None
        self._step_ms: list[float] = []
        self._game_id: str = "unknown"

    def _inner_step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        t0 = time.perf_counter()
        if detect_new_game(obs, self._prev_elapsed_s):
            self._cropper.reset()
            self._telemetry.reset()
            self._step_ms.clear()
            info = obs.info if isinstance(obs.info, dict) else {}
            self._game_id = str(info.get("game_id", "unknown"))
        self._prev_elapsed_s = float(obs.elapsed_s)

        img = self._telemetry.update(obs)
        if img is not None:
            if self._cropper.crop_box is None:
                self._cropper.detect_crop(img)
            _ = self._cropper.prepare_view(img, max_dim=640)

        if should_skip_active_program(obs, self._telemetry):
            action = Action(tool="skip", params={})
        else:
            rel = clear_dangling_holds(obs)
            if rel is not None:
                action = rel
            else:
                probe = early_start_probe(obs, self._telemetry)
                action = probe if probe is not None else Action(tool="skip", params={})

        self._telemetry.record_dispatch(float(obs.elapsed_s), action)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._step_ms.append(dt_ms)

        if len(self._step_ms) % 25 == 0:
            s = sorted(self._step_ms)
            mean_ms = sum(s) / len(s)
            p95_ms = s[min(len(s) - 1, int(0.95 * len(s)))]
            print(
                f"[tier0] game={self._game_id} crop={self._cropper.crop_box} "
                f"n={len(s)} mean_ms={mean_ms:.2f} p95_ms={p95_ms:.2f}",
                file=sys.stderr,
                flush=True,
            )
        return action

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        return self._watchdog.run(self._inner_step, obs, tools)


def main() -> None:
    """Run headless benchmark on all 4 sample games for 0.25 minutes each."""
    import os
    import subprocess

    raw_dir = _REPO_ROOT / "data" / "raw"
    games = ["asteroid_capitalist", "blarglike", "cavebots", "off_line"]
    env = {**os.environ, "GGA_HEADLESS": "1"}
    for game_id in games:
        print(f"=== {game_id} ===", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "gga.game",
                "--game",
                game_id,
                "--agent",
                str(Path(__file__).resolve()),
                "--minutes",
                "0.25",
            ],
            cwd=str(raw_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        print(proc.stdout.strip(), flush=True)
        # Print only the last [tier0] summary line from stderr
        t0_lines = [ln for ln in proc.stderr.splitlines() if ln.startswith("[tier0]")]
        if t0_lines:
            print(t0_lines[-1], flush=True)
        if proc.returncode != 0:
            print(f"EXIT={proc.returncode}\n{proc.stderr}", flush=True)
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
