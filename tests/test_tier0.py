"""Comprehensive unit tests for Tier 0 CPU perception and control guards."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation  # noqa: E402
from src.control_loop import (  # noqa: E402
    clear_dangling_holds,
    early_start_probe,
    should_skip_active_program,
)
from src.perception import CanvasCropper, FrameTelemetry, MotionExtractor  # noqa: E402


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


def _make_obs(
    img: np.ndarray,
    elapsed_s: float = 0.2,
    program_left_s: float = 0.0,
    last_action=None,
    frames=None,
    held=None,
) -> Observation:
    h, w = img.shape[:2]
    return Observation(
        image=_encode_jpg(img),
        elapsed_s=elapsed_s,
        info={"width": w, "height": h, "remaining_s": 60.0},
        frames=frames or [],
        held=held or {"keys": [], "buttons": [], "pointer": None},
        program_left_s=program_left_s,
        last_action={} if last_action is None else last_action,
    )


def test_canvas_cropper_letterbox_and_full_bleed() -> None:
    # 1600x1000 black letterbox with 800x600 content centered at (400, 200)
    img = np.zeros((1000, 1600, 3), dtype=np.uint8)
    img[200:800, 400:1200] = (40, 180, 90)
    cropper = CanvasCropper(tol=12)
    box = cropper.detect_crop(img)
    assert box == (400, 200, 800, 600)
    assert cropper.is_cropped is True

    # Exact inverse coordinate mapping: corners + center + out-of-range clamp
    assert cropper.norm_to_viewport(0, 0, 1600, 1000) == (400, 200)
    assert cropper.norm_to_viewport(999, 999, 1600, 1000) == (1199, 799)
    cx, cy = cropper.norm_to_viewport(499.5, 499.5, 1600, 1000)
    assert abs(cx - 800) <= 1 and abs(cy - 500) <= 1
    assert cropper.norm_to_viewport(-100, 5000, 1600, 1000) == (400, 799)

    # Full-bleed non-uniform border disables cropping automatically
    rng = np.random.default_rng(42)
    full_bleed = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    cropper.reset()
    assert cropper.detect_crop(full_bleed) == (0, 0, 640, 480)
    assert cropper.is_cropped is False


def test_canvas_cropper_maybe_revalidate_expands_never_shrinks() -> None:
    cropper = CanvasCropper(tol=12)
    # Title screen: small 400x300 box centered in 1600x900 black canvas
    title = np.zeros((900, 1600, 3), dtype=np.uint8)
    title[300:600, 600:1000] = (200, 100, 50)
    assert cropper.detect_crop(title) == (600, 300, 400, 300)
    assert cropper.is_cropped is True

    # Gameplay fills the entire viewport (non-uniform edges)
    rng = np.random.default_rng(7)
    gameplay = rng.integers(0, 256, size=(900, 1600, 3), dtype=np.uint8)
    # Below MAD threshold and force=False -> keeps cached crop
    assert cropper.maybe_revalidate(gameplay, force=False, mad=0.01) == (600, 300, 400, 300)
    # Above MAD threshold -> expands to full viewport immediately
    assert cropper.maybe_revalidate(gameplay, force=False, mad=0.25) == (0, 0, 1600, 900)
    assert cropper.is_cropped is False
    # Calling again on the smaller title screen must NOT shrink back
    assert cropper.maybe_revalidate(title, force=True, mad=0.5) == (0, 0, 1600, 900)


def test_frame_telemetry_static_restart_and_attribution() -> None:
    tel = FrameTelemetry()
    start_img = np.zeros((120, 160, 3), dtype=np.uint8)
    start_img[20:40, 20:40] = (255, 255, 255)
    start_jpg = _encode_jpg(start_img)

    # First 3 ticks: static early-episode reference
    for i in range(3):
        tel.update(_make_obs(start_img, elapsed_s=0.2 * i))
    assert tel.is_static is True
    assert tel.consecutive_static_ticks == 3

    # Distinct mid-game frame
    mid_img = np.full((120, 160, 3), (30, 60, 200), dtype=np.uint8)
    mid_jpg = _encode_jpg(mid_img)
    tel.record_dispatch(0.6, Action("press_key", {"key": "Space"}))
    tel.update(_make_obs(mid_img, elapsed_s=0.8))
    assert tel.is_static is False
    assert tel.last_attributed_action == ("press_key", "Space")

    # Refusal must NOT increment noop_counts
    tel.record_dispatch(1.0, Action("press_key", {"key": "ArrowUp"}))
    tel.update(_make_obs(mid_img, elapsed_s=1.2, last_action={"ok": False, "error": "bad key"}))
    assert tel.last_refusal == "bad key"
    assert tel.noop_counts.get(("press_key", "ArrowUp"), 0) == 0

    # Extra tick so tick_count > 5, then silent restart back to start_img
    tel.update(_make_obs(mid_img, elapsed_s=1.4))
    restart_obs = _make_obs(
        start_img,
        elapsed_s=1.6,
        frames=[(1.5, mid_jpg), (1.6, start_jpg)],
    )
    tel.update(restart_obs)
    assert tel.restart_detected is True
    assert tel.pre_death_frame == mid_jpg
    note = tel.format_telemetry_note()
    assert len(note.splitlines()) <= 3


def test_motion_extractor_blobs_and_plk() -> None:
    prev = np.zeros((200, 320, 3), dtype=np.uint8)
    curr = np.zeros((200, 320, 3), dtype=np.uint8)
    prev[60:120, 80:140] = (255, 255, 255)
    curr[60:120, 96:156] = (255, 255, 255)  # shifted +16 px in x

    blobs = MotionExtractor.detect_moving_blobs(prev, curr)
    assert len(blobs) >= 1
    assert blobs[0]["vx"] > 0

    prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    curr_g = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
    t0 = time.monotonic()
    vx, _vy, count = MotionExtractor.track_sparse_plk(prev_g, curr_g, max_corners=40)
    dt_ms = (time.monotonic() - t0) * 1000.0
    assert count > 0
    assert vx > 0
    assert dt_ms < 50.0  # generous CI/laptop bound


def test_control_loop_guards() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    tel = FrameTelemetry()

    # should_skip_active_program
    obs_active = _make_obs(img, elapsed_s=1.0, program_left_s=0.5)
    assert should_skip_active_program(obs_active, tel, min_remaining_s=0.18) is True
    tel.restart_detected = True
    assert should_skip_active_program(obs_active, tel, min_remaining_s=0.18) is False
    tel.restart_detected = False

    # early_start_probe: only when static >= 3 and elapsed <= 15s; never Escape
    tel.consecutive_static_ticks = 3
    for tick in range(3, 9):
        tel.consecutive_static_ticks = tick
        a = early_start_probe(_make_obs(img, elapsed_s=2.0), tel, max_elapsed_s=15.0)
        assert a is not None
        assert not (a.tool == "press_key" and a.params.get("key") == "Escape")
    assert early_start_probe(_make_obs(img, elapsed_s=20.0), tel, max_elapsed_s=15.0) is None
    tel.consecutive_static_ticks = 0
    assert early_start_probe(_make_obs(img, elapsed_s=2.0), tel, max_elapsed_s=15.0) is None

    # clear_dangling_holds
    stuck = _make_obs(img, program_left_s=0.0, held={"keys": ["ArrowLeft"], "buttons": [], "pointer": None})
    rel = clear_dangling_holds(stuck)
    assert rel is not None and rel.tool == "sequence"
    clean = _make_obs(img, program_left_s=0.0, held={"keys": [], "buttons": [], "pointer": None})
    assert clear_dangling_holds(clean) is None


def test_no_hardcoded_paths_in_src() -> None:
    src_dir = _REPO_ROOT / "src"
    for py in src_dir.glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "/home/" not in text, f"Hardcoded /home/ found in {py}"
        assert "/kaggle/input" not in text, f"Hardcoded /kaggle/input found in {py}"
