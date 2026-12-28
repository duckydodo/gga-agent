"""Zero-browser deterministic synthetic games for end-to-end GGA agent verification."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation, ToolSpec, tools as gga_tools  # noqa: E402


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


class TargetClickerEnv:
    """640x400 with 40px black letterboxing (560x320 active playfield at (40, 40)).
    A bright red circle moves horizontally; clicking within 25px of its center scores +1.
    """

    def __init__(self) -> None:
        self.raw_w = 640
        self.raw_h = 400
        self.pad = 40
        self.tick = 0
        self.score = 0
        self.tx = 160
        self.ty = 200
        self.vx = 18

    def tools(self) -> list[ToolSpec]:
        return gga_tools(self.raw_w, self.raw_h)

    def _render(self) -> np.ndarray:
        img = np.zeros((self.raw_h, self.raw_w, 3), dtype=np.uint8)
        # Playfield background (dark blue-gray)
        img[self.pad : self.raw_h - self.pad, self.pad : self.raw_w - self.pad] = (35, 35, 45)
        cv2.circle(img, (int(self.tx), int(self.ty)), 18, (0, 0, 255), -1)
        return img

    def observe(self, elapsed_s: float, last_action: dict | None = None) -> Observation:
        jpg = _encode_jpg(self._render())
        return Observation(
            image=jpg,
            elapsed_s=elapsed_s,
            info={
                "width": self.raw_w,
                "height": self.raw_h,
                "description": "Click the moving red circle.",
                "controls": "Left-click on the target.",
            },
            frames=[(elapsed_s, jpg)],
            last_action={} if last_action is None else last_action,
        )

    def step(self, action: Action) -> dict:
        if action.tool == "click":
            x = int(action.params.get("x", -1))
            y = int(action.params.get("y", -1))
            if ((x - self.tx) ** 2 + (y - self.ty) ** 2) ** 0.5 <= 25.0:
                self.score += 1
        self.tx += self.vx
        if self.tx < self.pad + 30 or self.tx > self.raw_w - self.pad - 30:
            self.vx = -self.vx
            self.tx += self.vx
        self.tick += 1
        return {"tool": action.tool, "ok": True, "error": None}


class PaddleDodgeEnv:
    """Keyboard-only 640x400 with 40px black letterboxing.
    Exposes ONLY `press_key` and `skip` tools (no mouse tools).
    """

    def __init__(self) -> None:
        self.raw_w = 640
        self.raw_h = 400
        self.pad = 40
        self.px = 320
        self.bx = 200
        self.by = 80
        self.score = 0
        self.actions_seen: list[str] = []

    def tools(self) -> list[ToolSpec]:
        return [t for t in gga_tools(self.raw_w, self.raw_h) if t.name in ("press_key", "skip")]

    def _render(self) -> np.ndarray:
        img = np.zeros((self.raw_h, self.raw_w, 3), dtype=np.uint8)
        img[self.pad : self.raw_h - self.pad, self.pad : self.raw_w - self.pad] = (20, 20, 30)
        cv2.circle(img, (int(self.bx), int(self.by)), 10, (255, 255, 255), -1)
        cv2.rectangle(img, (self.px - 35, 330), (self.px + 35, 346), (0, 255, 0), -1)
        return img

    def observe(self, elapsed_s: float, last_action: dict | None = None) -> Observation:
        jpg = _encode_jpg(self._render())
        return Observation(
            image=jpg,
            elapsed_s=elapsed_s,
            info={
                "width": self.raw_w,
                "height": self.raw_h,
                "description": "Catch the falling white ball with the green paddle.",
                "controls": "ArrowLeft and ArrowRight only (keyboard only).",
            },
            frames=[(elapsed_s, jpg)],
            last_action={} if last_action is None else last_action,
        )

    def step(self, action: Action) -> dict:
        self.actions_seen.append(action.tool)
        if action.tool == "press_key":
            k = action.params.get("key")
            if k == "ArrowLeft":
                self.px = max(self.pad + 35, self.px - 24)
            elif k == "ArrowRight":
                self.px = min(self.raw_w - self.pad - 35, self.px + 24)
        self.by += 20
        if self.by >= 330:
            if abs(self.bx - self.px) <= 45:
                self.score += 1
            self.by = 80
            self.bx = 160 + ((self.bx + 97) % 320)
        return {"tool": action.tool, "ok": True, "error": None}


class MenuStartPuzzleEnv:
    """Static title screen until user clicks centered START button, then full-bleed moving target."""

    def __init__(self) -> None:
        self.raw_w = 640
        self.raw_h = 400
        self.started = False
        self.tx = 120
        self.score = 0

    def tools(self) -> list[ToolSpec]:
        return gga_tools(self.raw_w, self.raw_h)

    def _render(self) -> np.ndarray:
        if not self.started:
            img = np.zeros((self.raw_h, self.raw_w, 3), dtype=np.uint8)
            cv2.rectangle(img, (240, 160), (400, 240), (60, 180, 60), -1)
            cv2.putText(img, "START", (272, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            return img
        # Full-bleed gameplay with colorful border
        img = np.full((self.raw_h, self.raw_w, 3), (40, 80, 120), dtype=np.uint8)
        cv2.rectangle(img, (0, 0), (self.raw_w - 1, self.raw_h - 1), (200, 100, 40), 6)
        cv2.circle(img, (self.tx, 200), 22, (0, 0, 255), -1)
        return img

    def observe(self, elapsed_s: float, last_action: dict | None = None) -> Observation:
        jpg = _encode_jpg(self._render())
        return Observation(
            image=jpg,
            elapsed_s=elapsed_s,
            info={
                "width": self.raw_w,
                "height": self.raw_h,
                "description": "Click START, then play.",
                "controls": "Click START button.",
            },
            frames=[(elapsed_s, jpg)],
            last_action={} if last_action is None else last_action,
        )

    def step(self, action: Action) -> dict:
        if not self.started and action.tool == "click":
            x = int(action.params.get("x", -1))
            y = int(action.params.get("y", -1))
            if 240 <= x <= 400 and 160 <= y <= 240:
                self.started = True
        elif self.started:
            self.tx = 80 + ((self.tx + 25) % 480)
        return {"tool": action.tool, "ok": True, "error": None}
