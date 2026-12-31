"""Tier 1 fast non-thinking VLM actor client using stdlib HTTP/SSE (zero extra deps)."""
from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any

import cv2
import numpy as np

from gga.protocol import Action, Observation, ToolSpec

from src.perception import CanvasCropper, FrameTelemetry, build_motion_overlay_or_strip
from src.protocol_guard import sanitize_action

logger = logging.getLogger(__name__)

STATIC_SYSTEM_PROMPT = (
    "You are a fast real-time gaming agent. Return ONLY one JSON object "
    '{"tool": "<name>", "params": {...}} with zero prose or markdown. '
    "Prefer 1.5-2.5s `sequence` macros over single primitive steps to stay ahead of the 200ms tick grid. "
    "Use normalized [0, 999] coordinates relative to the cropped image view (0,0 top-left; 999,999 bottom-right)."
)


def build_static_tool_schema(tools: list[ToolSpec]) -> str:
    """Build a frozen, deterministic tool schema string for prefix caching."""
    lines = []
    for t in sorted(tools, key=lambda x: x.name):
        lines.append(f"- {t.name}: {json.dumps(t.parameters, separators=(',', ':'), sort_keys=True)}")
    return "TOOLS:\n" + "\n".join(lines)


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Incrementally extract the first complete top-level JSON object from `text`."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : idx + 1]
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
                return None
    return None


def _remap_coords(
    tool: str,
    params: dict[str, Any],
    cropper: CanvasCropper,
    raw_w: int,
    raw_h: int,
) -> dict[str, Any]:
    """Remap normalized [0, 999] coordinates returned by the VLM to raw viewport pixels."""
    out = dict(params)
    if tool in ("click", "move", "scroll") and "x" in out and "y" in out:
        try:
            vx, vy = cropper.norm_to_viewport(out["x"], out["y"], raw_w, raw_h)
            out["x"], out["y"] = vx, vy
        except (TypeError, ValueError):
            pass
    elif tool == "drag":
        if "x" in out and "y" in out:
            try:
                out["x"], out["y"] = cropper.norm_to_viewport(out["x"], out["y"], raw_w, raw_h)
            except (TypeError, ValueError):
                pass
        if "x2" in out and "y2" in out:
            try:
                out["x2"], out["y2"] = cropper.norm_to_viewport(out["x2"], out["y2"], raw_w, raw_h)
            except (TypeError, ValueError):
                pass
    elif tool == "sequence" and isinstance(out.get("steps"), list):
        new_steps = []
        for step in out["steps"]:
            if isinstance(step, dict) and "x" in step and "y" in step and step["x"] is not None and step["y"] is not None:
                sc = dict(step)
                try:
                    sc["x"], sc["y"] = cropper.norm_to_viewport(sc["x"], sc["y"], raw_w, raw_h)
                except (TypeError, ValueError):
                    pass
                new_steps.append(sc)
            else:
                new_steps.append(step)
        out["steps"] = new_steps
    return out


class FastActor:
    """Prefix-cached, streaming SSE client for a local OpenAI-compatible SGLang server."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout_s: float = 12.0,
        max_tokens: int = 220,
        history_len: int = 6,
        jpeg_quality: int = 80,
        use_prefill: bool = False,
    ) -> None:
        self.url = url or os.environ.get("GGA_LLM_URL", "http://127.0.0.1:30000/v1/chat/completions")
        self.model = model or os.environ.get("GGA_LLM_MODEL", "default")
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.jpeg_quality = int(jpeg_quality)
        self.use_prefill = bool(use_prefill)

        self._schema_text: str | None = None
        self._brief_text: str | None = None
        self._recent: deque[str] = deque(maxlen=max(1, int(history_len)))
        self._outcomes: deque[list[Any]] = deque(maxlen=max(1, int(history_len)))
        self._last_good_action: Action | None = None
        self.last_prefix: str = ""
        self.calls: int = 0
        self.fallbacks: int = 0

    def reset(self) -> None:
        """Reset per-game cached brief, schema, action history, and fallback."""
        self._schema_text = None
        self._brief_text = None
        self._recent.clear()
        self._outcomes.clear()
        self._last_good_action = None
        self.last_prefix = ""
        self.calls = 0
        self.fallbacks = 0

    def record_last_outcome(self, mad_delta: float) -> None:
        """Attach the observed frame MAD delta to the most recent recorded action."""
        if self._outcomes and self._outcomes[-1][2] is None:
            self._outcomes[-1][2] = float(mad_delta)

    def _viewport_from_obs_or_tools(self, obs: Observation, tools: list[ToolSpec]) -> tuple[int, int]:
        info = obs.info if isinstance(obs.info, dict) else {}
        w = info.get("width")
        h = info.get("height")
        if w is not None and h is not None:
            try:
                return (int(w), int(h))
            except (TypeError, ValueError):
                pass
        for t in tools:
            props = t.parameters.get("properties", {}) if isinstance(t.parameters, dict) else {}
            xp = props.get("x")
            yp = props.get("y")
            if isinstance(xp, dict) and isinstance(yp, dict) and "maximum" in xp and "maximum" in yp:
                try:
                    return (int(xp["maximum"]) + 1, int(yp["maximum"]) + 1)
                except (TypeError, ValueError):
                    pass
        return (1600, 1000)

    def _ensure_prefix(self, obs: Observation, tools: list[ToolSpec]) -> str:
        if self._schema_text is None:
            self._schema_text = build_static_tool_schema(tools)
        if self._brief_text is None:
            info = obs.info if isinstance(obs.info, dict) else {}
            desc = str(info.get("description", "")).strip()
            ctrls = str(info.get("controls", "")).strip()
            vw, vh = self._viewport_from_obs_or_tools(obs, tools)
            self._brief_text = (
                f"GAME_BRIEF:\nviewport: {vw}x{vh}\ndescription: {desc}\ncontrols: {ctrls}"
            )
        prefix = f"{STATIC_SYSTEM_PROMPT}\n\n{self._schema_text}\n\n{self._brief_text}"
        self.last_prefix = prefix
        return prefix

    def _encode_view_b64(
        self,
        img_bgr: np.ndarray,
        cropper: CanvasCropper,
        prev_img_bgr: np.ndarray | None = None,
        mad: float = 0.0,
    ) -> str:
        use_strip = os.environ.get("GGA_TEMPORAL_STRIP", "1") == "1"
        if use_strip and prev_img_bgr is not None and mad >= 0.004:
            curr_v = cropper.prepare_view(img_bgr, max_dim=640)
            prev_v = cropper.prepare_view(prev_img_bgr, max_dim=640)
            view = build_motion_overlay_or_strip(prev_v, curr_v, max_dim=960)
        else:
            view = cropper.prepare_view(img_bgr, max_dim=640)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def build_payload(
        self,
        obs: Observation,
        tools: list[ToolSpec],
        img_bgr: np.ndarray | None,
        cropper: CanvasCropper,
        telemetry: FrameTelemetry,
        prev_img_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Construct OpenAI-compatible streaming payload with strict prefix caching."""
        prefix = self._ensure_prefix(obs, tools)
        allowed_names = ", ".join(sorted(t.name for t in tools if hasattr(t, "name")))
        tail_lines = []
        if allowed_names:
            tail_lines.append(f"ALLOWED_TOOLS: {allowed_names}")
        last_act = getattr(obs, "last_action", None)
        if isinstance(last_act, dict) and last_act.get("ok") is False:
            err_msg = str(last_act.get("error") or "refused").strip()[:200]
            tail_lines.append(f"LAST_REFUSAL: {err_msg} (fix key/coords/params)")
        if self._recent:
            tail_lines.append("RECENT_ACTIONS:\n" + "\n".join(self._recent))
        if self._outcomes:
            parts = []
            for tool_n, sp, md in self._outcomes:
                md_s = "?" if md is None else f"{md:.4f}"
                parts.append(f"{tool_n}({sp})->mad={md_s}")
            tail_lines.append("LAST_OUTCOMES: " + "; ".join(parts))
        tail_lines.append("TELEMETRY:\n" + telemetry.format_telemetry_note())
        tail_text = "\n\n".join(tail_lines)

        user_content: list[dict[str, Any]] = [{"type": "text", "text": tail_text}]
        if img_bgr is not None:
            b64 = self._encode_view_b64(img_bgr, cropper, prev_img_bgr=prev_img_bgr, mad=telemetry.last_mad)
            if b64:
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prefix},
            {"role": "user", "content": user_content},
        ]
        if self.use_prefill:
            messages.append({"role": "assistant", "content": '{"tool":'})

        return {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _stream_first_json(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + self.timeout_s
        last_exc: Exception | None = None
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            accum = '{"tool":' if self.use_prefill else ""
            try:
                with opener.open(req, timeout=remaining) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        chunk_str = line[5:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(chunk_str)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if not content:
                            continue
                        accum += content
                        if "}" in content:
                            parsed = _extract_first_json_object(accum)
                            if parsed is not None:
                                return parsed
                return _extract_first_json_object(accum)
            except (ConnectionResetError, urllib.error.URLError) as exc:
                last_exc = exc
                if attempt == 0 and (deadline - time.monotonic()) > 0.30:
                    time.sleep(0.25)
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise TimeoutError("FastActor timeout exceeded")

    def _fallback_action(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        self.fallbacks += 1
        if self._last_good_action is not None:
            return sanitize_action(self._last_good_action, obs, tools)
        return Action(tool="skip", params={})

    def act(
        self,
        obs: Observation,
        tools: list[ToolSpec],
        img_bgr: np.ndarray | None,
        cropper: CanvasCropper,
        telemetry: FrameTelemetry,
        prev_img_bgr: np.ndarray | None = None,
    ) -> Action:
        """Query the local SGLang server, remap [0, 999] coords, and sanitize."""
        self.calls += 1
        payload = self.build_payload(obs, tools, img_bgr, cropper, telemetry, prev_img_bgr=prev_img_bgr)
        try:
            raw_obj = self._stream_first_json(payload)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("FastActor HTTP/parse error: %s", exc)
            return self._fallback_action(obs, tools)

        if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("tool"), str):
            logger.warning("FastActor received malformed JSON object: %r", raw_obj)
            return self._fallback_action(obs, tools)

        tool = raw_obj["tool"]
        params = raw_obj.get("params") if isinstance(raw_obj.get("params"), dict) else {}

        info = obs.info if isinstance(obs.info, dict) else {}
        raw_w = int(info.get("width", 1600))
        raw_h = int(info.get("height", 1000))
        remapped = _remap_coords(tool, params, cropper, raw_w, raw_h)
        action = sanitize_action(Action(tool=tool, params=remapped), obs, tools)
        if action.tool != "skip":
            self._last_good_action = action
        short_params = json.dumps(action.params, separators=(",", ":"))[:80]
        self._recent.append(f"t={obs.elapsed_s:.1f} {action.tool}({short_params})")
        self._outcomes.append([action.tool, short_params, None])
        return action
