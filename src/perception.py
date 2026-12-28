"""Sub-2 ms deterministic CPU perception, telemetry, and sparse motion helpers for GGA."""
from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np

from gga.protocol import Action, Observation


def decode_jpeg(data: bytes | bytearray | memoryview | Any) -> np.ndarray | None:
    """Fast JPEG decode to BGR uint8 ndarray. Returns None on empty/corrupt/unsupported input."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    if len(data) == 0:
        return None
    try:
        buf = np.frombuffer(data, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except (TypeError, ValueError, cv2.error):
        return None


def _thumb_gray(img_bgr: np.ndarray, size: tuple[int, int] = (32, 18)) -> np.ndarray:
    """Compute a normalized [0, 1] float32 grayscale thumbnail (default 32x18)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


class CanvasCropper:
    """Flat-border-gated letterbox cropper with exact inverse [0, 999] coordinate mapping."""

    def __init__(self, tol: int = 12, border_px: int = 4) -> None:
        self.tol = int(tol)
        self.border_px = max(1, int(border_px))
        self.crop_box: tuple[int, int, int, int] | None = None
        self.raw_size: tuple[int, int] | None = None
        self.is_cropped: bool = False

    def reset(self) -> None:
        self.crop_box = None
        self.raw_size = None
        self.is_cropped = False

    def detect_crop(self, img_bgr: np.ndarray) -> tuple[int, int, int, int]:
        """Detect tight non-background bbox (x0, y0, w_crop, h_crop) iff all 4 outer
        perimeter strips share one uniform flat color within `self.tol`.
        Otherwise returns full frame (0, 0, W, H).
        """
        h, w = img_bgr.shape[:2]
        self.raw_size = (w, h)
        b = min(self.border_px, h // 4, w // 4)
        if b < 1 or h < 8 or w < 8:
            self.crop_box = (0, 0, w, h)
            self.is_cropped = False
            return self.crop_box

        top = img_bgr[:b, :, :].reshape(-1, 3)
        bottom = img_bgr[h - b :, :, :].reshape(-1, 3)
        left = img_bgr[:, :b, :].reshape(-1, 3)
        right = img_bgr[:, w - b :, :].reshape(-1, 3)

        # Reference background color: median across all 4 perimeter strips
        perimeter = np.concatenate([top, bottom, left, right], axis=0)
        bg = np.median(perimeter, axis=0)

        # Every perimeter pixel must be within tolerance of bg (flat-border safety gate)
        max_dev = np.max(np.abs(perimeter.astype(np.int16) - bg.astype(np.int16)))
        if max_dev > self.tol:
            self.crop_box = (0, 0, w, h)
            self.is_cropped = False
            return self.crop_box

        # Mask of pixels that differ from bg beyond tolerance
        diff = np.max(np.abs(img_bgr.astype(np.int16) - bg.astype(np.int16)), axis=2)
        ys, xs = np.where(diff > self.tol)
        if xs.size == 0 or ys.size == 0:
            self.crop_box = (0, 0, w, h)
            self.is_cropped = False
            return self.crop_box

        x0 = int(xs.min())
        x1 = int(xs.max())
        y0 = int(ys.min())
        y1 = int(ys.max())
        wc = x1 - x0 + 1
        hc = y1 - y0 + 1

        # Reject degenerate tiny crops (< 8 px)
        if wc < 8 or hc < 8:
            self.crop_box = (0, 0, w, h)
            self.is_cropped = False
            return self.crop_box

        self.crop_box = (x0, y0, wc, hc)
        self.is_cropped = (x0 > 0 or y0 > 0 or wc < w or hc < h)
        return self.crop_box

    def maybe_revalidate(
        self,
        img_bgr: np.ndarray,
        force: bool = False,
        mad: float = 0.0,
        mad_thresh: float = 0.12,
    ) -> tuple[int, int, int, int]:
        """Re-check the outer perimeter on major scene jumps (or when forced).

        Monotonic safety: only EXPANDS or disables the crop if gameplay fills more
        of the viewport than the cached title-screen crop; never shrinks mid-game.
        """
        h, w = img_bgr.shape[:2]
        if self.crop_box is None or self.raw_size != (w, h):
            return self.detect_crop(img_bgr)
        if not self.is_cropped:
            return self.crop_box
        if not force and mad < mad_thresh:
            return self.crop_box

        old_x0, old_y0, old_wc, old_hc = self.crop_box
        new_x0, new_y0, new_wc, new_hc = self.detect_crop(img_bgr)

        # Union of old and new boxes so we never shrink mid-game
        ux0 = min(old_x0, new_x0)
        uy0 = min(old_y0, new_y0)
        ux1 = max(old_x0 + old_wc, new_x0 + new_wc)
        uy1 = max(old_y0 + old_hc, new_y0 + new_hc)
        uw = ux1 - ux0
        uh = uy1 - uy0
        self.crop_box = (ux0, uy0, uw, uh)
        self.raw_size = (w, h)
        self.is_cropped = (ux0 > 0 or uy0 > 0 or uw < w or uh < h)
        return self.crop_box

    def prepare_view(
        self,
        img_bgr: np.ndarray,
        max_dim: int = 640,
        min_upscale_trigger: int = 360,
        max_upscale: float = 2.5,
    ) -> np.ndarray:
        """Crop (using cached or freshly detected box) and resize cleanly."""
        h, w = img_bgr.shape[:2]
        if self.crop_box is None or self.raw_size != (w, h):
            self.detect_crop(img_bgr)
        assert self.crop_box is not None
        x0, y0, wc, hc = self.crop_box
        cropped = img_bgr[y0 : y0 + hc, x0 : x0 + wc]

        long_side = max(wc, hc)
        if long_side <= 0:
            return cropped

        if long_side > max_dim:
            scale = max_dim / float(long_side)
            interp = cv2.INTER_AREA
        elif long_side < min_upscale_trigger:
            scale = min(max_upscale, max_dim / float(long_side))
            interp = cv2.INTER_LINEAR
        else:
            return cropped

        new_w = max(1, int(round(wc * scale)))
        new_h = max(1, int(round(hc * scale)))
        return cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    def norm_to_viewport(
        self,
        x_norm: float,
        y_norm: float,
        raw_w: int,
        raw_h: int,
    ) -> tuple[int, int]:
        """Inverse-map normalized [0, 999] coordinates on the cropped canvas
        back to raw viewport pixels, rounded and clamped to [0, raw_w-1] x [0, raw_h-1].
        """
        xn = max(0.0, min(999.0, float(x_norm)))
        yn = max(0.0, min(999.0, float(y_norm)))

        if self.crop_box is not None and self.raw_size == (raw_w, raw_h):
            x0, y0, wc, hc = self.crop_box
        else:
            x0, y0, wc, hc = (0, 0, raw_w, raw_h)

        px = x0 + (xn / 999.0) * max(0, wc - 1)
        py = y0 + (yn / 999.0) * max(0, hc - 1)

        ix = max(0, min(raw_w - 1, int(round(px))))
        iy = max(0, min(raw_h - 1, int(round(py))))
        return (ix, iy)


def _action_bucket(action: Action | dict[str, Any]) -> tuple[str, str]:
    if isinstance(action, Action):
        tool = action.tool
        params = action.params if isinstance(action.params, dict) else {}
    elif isinstance(action, dict):
        tool = str(action.get("tool", "unknown"))
        params = action.get("params", {}) if isinstance(action.get("params"), dict) else {}
    else:
        return ("unknown", "")

    if "key" in params:
        return (tool, str(params["key"]))
    if "keys" in params and isinstance(params["keys"], (list, tuple)):
        return (tool, "+".join(str(k) for k in params["keys"]))
    if "x" in params and "y" in params:
        try:
            bx = int(float(params["x"])) // 100
            by = int(float(params["y"])) // 100
            return (tool, f"cell:{bx},{by}")
        except (TypeError, ValueError):
            pass
    return (tool, "")


class FrameTelemetry:
    """Per-game stateful frame telemetry, silent restart detector, and action attribution."""

    def __init__(
        self,
        static_mad_thresh: float = 0.004,
        restart_jump_thresh: float = 0.12,
        restart_match_thresh: float = 0.035,
    ) -> None:
        self.static_mad_thresh = float(static_mad_thresh)
        self.restart_jump_thresh = float(restart_jump_thresh)
        self.restart_match_thresh = float(restart_match_thresh)
        self.reset()

    def reset(self) -> None:
        self.tick_count: int = 0
        self.prev_thumb: np.ndarray | None = None
        self.last_mad: float = 0.0
        self.is_static: bool = False
        self.consecutive_static_ticks: int = 0
        self.early_refs: list[np.ndarray] = []
        self.restart_detected: bool = False
        self.restart_count: int = 0
        self.pre_death_frame: bytes | None = None
        self._pending_actions: deque[tuple[float, tuple[str, str]]] = deque(maxlen=16)
        self.noop_counts: dict[tuple[str, str], int] = {}
        self.last_refusal: str | None = None
        self.last_attributed_action: tuple[str, str] | None = None
        self.last_attributed_diff: float = 0.0
        self.last_img_bgr: np.ndarray | None = None

    def record_dispatch(self, elapsed_s: float, action: Action) -> None:
        """Record when an action was dispatched so incoming frames can be attributed."""
        bucket = _action_bucket(action)
        self._pending_actions.append((float(elapsed_s), bucket))

    def _attribute_action(self, obs: Observation, mad: float) -> None:
        last_act = getattr(obs, "last_action", None)
        self.last_refusal = None
        if isinstance(last_act, dict) and last_act.get("ok") is False:
            self.last_refusal = str(last_act.get("error") or "refused")
            return  # Never count a refused action as a valid no-op

        if not self._pending_actions:
            return

        # Match the earliest pending action dispatched at or before obs.elapsed_s
        obs_t = float(obs.elapsed_s)
        matched: tuple[str, str] | None = None
        while self._pending_actions:
            disp_t, bucket = self._pending_actions[0]
            if disp_t <= obs_t:
                matched = self._pending_actions.popleft()[1]
            else:
                break

        if matched is None:
            return

        self.last_attributed_action = matched
        self.last_attributed_diff = mad
        if matched[0] == "skip":
            return
        if mad < self.static_mad_thresh:
            self.noop_counts[matched] = self.noop_counts.get(matched, 0) + 1
        else:
            self.noop_counts[matched] = 0

    def _extract_pre_death_frame(self, obs: Observation) -> bytes | None:
        """Lazily scan obs.frames (or obs.history) for the frame immediately preceding restart."""
        candidates: list[tuple[float, bytes]] = []
        if isinstance(obs.history, list):
            candidates.extend(obs.history)
        if isinstance(obs.frames, list):
            candidates.extend(obs.frames)
        if len(candidates) >= 2:
            # Return the frame just before the final frame
            return candidates[-2][1]
        if candidates:
            return candidates[0][1]
        return None

    def update(self, obs: Observation, img_bgr: np.ndarray | None = None) -> np.ndarray | None:
        """Update telemetry from `obs`. Only decodes `obs.image` unless restart is suspected."""
        if img_bgr is None:
            img_bgr = decode_jpeg(obs.image)
        if img_bgr is None:
            return None

        self.last_img_bgr = img_bgr
        self.tick_count += 1
        thumb = _thumb_gray(img_bgr)
        self.restart_detected = False

        if self.tick_count <= 3:
            self.early_refs.append(thumb.copy())

        if self.prev_thumb is not None:
            mad = _mad(self.prev_thumb, thumb)
            self.last_mad = mad
            self.is_static = mad < self.static_mad_thresh
            if self.is_static:
                self.consecutive_static_ticks += 1
            else:
                self.consecutive_static_ticks = 0

            # Silent restart detection: sudden jump + close match to early-episode ref
            if (
                self.tick_count > 5
                and mad >= self.restart_jump_thresh
                and any(_mad(thumb, ref) <= self.restart_match_thresh for ref in self.early_refs)
            ):
                self.restart_detected = True
                self.restart_count += 1
                self.pre_death_frame = self._extract_pre_death_frame(obs)
        else:
            self.last_mad = 0.0
            self.is_static = True
            self.consecutive_static_ticks = 1

        self.prev_thumb = thumb
        self._attribute_action(obs, self.last_mad)
        return img_bgr

    def format_telemetry_note(self) -> str:
        """Compact <=3-line telemetry summary for VLM prompts."""
        lines = [
            f"tick={self.tick_count} mad={self.last_mad:.4f} static={self.is_static} "
            f"(streak={self.consecutive_static_ticks}) restarts={self.restart_count}"
        ]
        if self.last_refusal:
            lines.append(f"last_refusal: {self.last_refusal[:100]}")
        top_noops = sorted(
            ((k, v) for k, v in self.noop_counts.items() if v >= 2),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        if top_noops:
            desc = ", ".join(f"{t}({p})x{c}" for (t, p), c in top_noops)
            lines.append(f"noops: {desc}")
        return "\n".join(lines[:3])


class MotionExtractor:
    """Lightweight CPU motion helpers (connected-component blobs + sparse Pyramidal LK)."""

    @staticmethod
    def detect_moving_blobs(
        prev_bgr: np.ndarray,
        curr_bgr: np.ndarray,
        scale_w: int = 160,
        scale_h: int = 100,
        diff_thresh: int = 20,
        min_area: int = 6,
    ) -> list[dict[str, float]]:
        """Detect moving blobs between two frames via downsampled absdiff + connected components.
        Returns list of {cx, cy, area, vx, vy} mapped back to `curr_bgr` pixel coordinates.
        """
        h, w = curr_bgr.shape[:2]
        if prev_bgr.shape[:2] != (h, w):
            return []

        p_small = cv2.resize(prev_bgr, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
        c_small = cv2.resize(curr_bgr, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
        p_gray = cv2.cvtColor(p_small, cv2.COLOR_BGR2GRAY) if p_small.ndim == 3 else p_small
        c_gray = cv2.cvtColor(c_small, cv2.COLOR_BGR2GRAY) if c_small.ndim == 3 else c_small

        diff = cv2.absdiff(c_gray, p_gray)
        _, mask = cv2.threshold(diff, int(diff_thresh), 255, cv2.THRESH_BINARY)
        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        sx = w / float(scale_w)
        sy = h / float(scale_h)

        # Estimate directional velocity from positive (appearing) vs negative (disappearing) mass
        signed = c_gray.astype(np.int16) - p_gray.astype(np.int16)
        blobs: list[dict[str, float]] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            roi = signed[by : by + bh, bx : bx + bw]
            pos = roi > int(diff_thresh)
            neg = roi < -int(diff_thresh)
            vx = 0.0
            vy = 0.0
            if np.any(pos) and np.any(neg):
                py, px = np.where(pos)
                ny, nx = np.where(neg)
                vx = float((np.mean(px) - np.mean(nx)) * sx)
                vy = float((np.mean(py) - np.mean(ny)) * sy)
            else:
                gpos = signed > int(diff_thresh)
                gneg = signed < -int(diff_thresh)
                if np.any(gpos) and np.any(gneg):
                    py, px = np.where(gpos)
                    ny, nx = np.where(gneg)
                    vx = float((np.mean(px) - np.mean(nx)) * sx)
                    vy = float((np.mean(py) - np.mean(ny)) * sy)
            cx = float(centroids[idx][0] * sx)
            cy = float(centroids[idx][1] * sy)
            blobs.append({"cx": cx, "cy": cy, "area": float(area * sx * sy), "vx": vx, "vy": vy})
        return blobs

    @staticmethod
    def track_sparse_plk(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        max_corners: int = 40,
    ) -> tuple[float, float, int]:
        """Sparse Pyramidal Lucas-Kanade optical flow.
        Returns (mean_vx, mean_vy, tracked_count).
        """
        if prev_gray.ndim == 3:
            prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
        if curr_gray.ndim == 3:
            curr_gray = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY)

        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=int(max_corners),
            qualityLevel=0.01,
            minDistance=7,
            blockSize=7,
        )
        if pts is None or len(pts) == 0:
            return (0.0, 0.0, 0)

        nxt, status, _err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )
        if nxt is None or status is None:
            return (0.0, 0.0, 0)

        good = status.reshape(-1) == 1
        if not np.any(good):
            return (0.0, 0.0, 0)

        flow = (nxt[good] - pts[good]).reshape(-1, 2)
        return (float(np.mean(flow[:, 0])), float(np.mean(flow[:, 1])), int(flow.shape[0]))


def build_motion_overlay_or_strip(
    prev_bgr: np.ndarray | None,
    curr_bgr: np.ndarray,
    max_dim: int = 960,
    divider_px: int = 2,
) -> np.ndarray:
    """Build a compact 2-panel horizontal strip [prev_half | curr_half] with a 2px divider.

    Total width is capped at `max_dim` so VLM image token count stays bounded while giving
    the Actor explicit temporal velocity/direction cues.
    """
    if prev_bgr is None or prev_bgr.shape[:2] != curr_bgr.shape[:2]:
        return curr_bgr
    h, w = curr_bgr.shape[:2]
    if h < 4 or w < 4:
        return curr_bgr

    # Each half gets up to (max_dim - divider_px) // 2 width
    half_max_w = max(2, (int(max_dim) - int(divider_px)) // 2)
    scale = min(1.0, half_max_w / float(w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    prev_s = cv2.resize(prev_bgr, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else prev_bgr
    curr_s = cv2.resize(curr_bgr, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else curr_bgr
    divider = np.full((nh, int(divider_px), 3), (0, 220, 255), dtype=np.uint8)
    return np.concatenate([prev_s, divider, curr_s], axis=1)
