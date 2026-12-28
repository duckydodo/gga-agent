"""Async thinking Coach (Tier 2) running on a background daemon thread."""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from gga.protocol import Observation

from src.controller_sandbox import CONTROLLER_FEW_SHOT, CONTROLLER_STATE_SCHEMA
from src.perception import CanvasCropper, FrameTelemetry

logger = logging.getLogger(__name__)

_CODE_BLOCK_RE = re.compile(r"```python\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_PLAYBOOK_RE = re.compile(r"PLAYBOOK:\s*(.+)", re.IGNORECASE)

COACH_SYSTEM_PROMPT = (
    "You are an expert game-playing strategy Coach. Analyze the game screenshot, brief, and fault telemetry. "
    "Respond with EITHER:\n"
    "1) A single fenced ```python ... ``` code block defining `def act(state: dict) -> dict | None:` "
    "using only `np`, `cv2`, `math`, `detect_moving_blobs`, `track_sparse_plk` (no imports of os/sys/open). "
    "Return `{\"tool\": ..., \"params\": {...}, \"normalized\": True}` or `None`.\n"
    "2) A concise <=2-line `PLAYBOOK: <strategy>` note.\n\n"
    f"{CONTROLLER_STATE_SCHEMA}\n\n{CONTROLLER_FEW_SHOT}"
)


@dataclass(frozen=True)
class CoachResult:
    game_gen: int
    dispatched_elapsed_s: float
    code: str | None
    playbook: str | None
    raw_text: str


def parse_coach_output(text: str) -> tuple[str | None, str | None]:
    """Extract either a fenced python block or a concise <=2-line PLAYBOOK note."""
    if not text:
        return (None, None)
    m_code = _CODE_BLOCK_RE.search(text)
    if m_code:
        code = m_code.group(1).strip()
        if "def act(" in code:
            return (code, None)
    m_pb = _PLAYBOOK_RE.search(text)
    if m_pb:
        lines = [ln.strip() for ln in text[m_pb.start() :].splitlines() if ln.strip()][:2]
        return (None, "\n".join(lines))
    return (None, None)


class AsyncCoach:
    """Non-blocking background Coach client calling the local SGLang server."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout_s: float = 45.0,
        max_coach_age_s: float = 12.0,
    ) -> None:
        self.url = url or os.environ.get("GGA_LLM_URL", "http://127.0.0.1:30000/v1/chat/completions")
        self.model = model or os.environ.get("GGA_LLM_MODEL", "default")
        self.timeout_s = float(timeout_s)
        self.max_coach_age_s = float(max_coach_age_s)

        self._lock = threading.Lock()
        self._in_flight: bool = False
        self._result: CoachResult | None = None
        self._game_gen: int = 0
        self.dispatches: int = 0
        self.dropped_stale: int = 0
        self.errors: int = 0

    def reset(self) -> None:
        with self._lock:
            self._game_gen += 1
            self._result = None
            self._in_flight = False
            self.dispatches = 0
            self.dropped_stale = 0
            self.errors = 0

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def poll(self, current_elapsed_s: float) -> CoachResult | None:
        """Non-blocking poll for a completed Coach reply. Drops stale or prior-game replies."""
        with self._lock:
            res = self._result
            self._result = None
            cur_gen = self._game_gen
        if res is None:
            return None
        if res.game_gen != cur_gen:
            self.dropped_stale += 1
            return None
        if (float(current_elapsed_s) - res.dispatched_elapsed_s) > self.max_coach_age_s:
            self.dropped_stale += 1
            logger.info(
                "AsyncCoach dropped stale reply (age=%.1fs > %.1fs)",
                float(current_elapsed_s) - res.dispatched_elapsed_s,
                self.max_coach_age_s,
            )
            return None
        return res

    def _encode_img(self, img_bgr: np.ndarray, cropper: CanvasCropper, max_dim: int = 960) -> str:
        view = cropper.prepare_view(img_bgr, max_dim=max_dim)
        ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _post_chat(self, payload: dict[str, Any]) -> str:
        import time

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + self.timeout_s
        last_exc: Exception | None = None
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                with opener.open(req, timeout=remaining) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                break
            except (ConnectionResetError, urllib.error.URLError) as exc:
                last_exc = exc
                if attempt == 0 and (deadline - time.monotonic()) > 0.30:
                    time.sleep(0.25)
                    continue
                raise
        else:
            if last_exc is not None:
                raise last_exc
            raise TimeoutError("AsyncCoach timeout exceeded")
        obj = json.loads(raw)
        choices = obj.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    def dispatch(
        self,
        obs: Observation,
        img_bgr: np.ndarray | None,
        cropper: CanvasCropper,
        telemetry: FrameTelemetry,
        min_thinking_tokens: int,
        reason: str,
        last_error: str | None = None,
        allowed_tools: list[str] | None = None,
        repair_context: dict[str, Any] | None = None,
    ) -> bool:
        """Spawn a background daemon request if none is currently in flight."""
        with self._lock:
            if self._in_flight:
                return False
            self._in_flight = True
            game_gen = self._game_gen
            self.dispatches += 1

        dispatched_s = float(obs.elapsed_s)
        info = obs.info if isinstance(obs.info, dict) else {}
        brief = f"description: {info.get('description', '')}\ncontrols: {info.get('controls', '')}"
        alert_parts = [f"reason={reason}"]
        if allowed_tools:
            alert_parts.append(f"ALLOWED_TOOLS: {', '.join(allowed_tools)}")
        alert_parts.append(telemetry.format_telemetry_note())
        if repair_context:
            tb = str(repair_context.get("traceback") or "")[:500]
            excerpt = str(repair_context.get("failed_code_excerpt") or "")[:500]
            skeys = ", ".join(repair_context.get("state_keys") or [])
            alert_parts.append(
                f"REPAIR_CONTEXT:\nstate_keys=[{skeys}]\nfailed_code:\n{excerpt}\ntraceback:\n{tb}"
            )
        elif last_error:
            alert_parts.append(f"controller_error:\n{last_error[:600]}")

        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": f"GAME_BRIEF:\n{brief}\n\nALERT:\n" + "\n".join(alert_parts)}
        ]
        if img_bgr is not None:
            b64 = self._encode_img(img_bgr, cropper, max_dim=960)
            if b64:
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )

        max_tokens = max(int(min_thinking_tokens) + 600, 3000)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": COACH_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.6,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": True},
        }

        def _worker() -> None:
            try:
                text = self._post_chat(payload)
                code, playbook = parse_coach_output(text)
                result = CoachResult(
                    game_gen=game_gen,
                    dispatched_elapsed_s=dispatched_s,
                    code=code,
                    playbook=playbook,
                    raw_text=text,
                )
                with self._lock:
                    if game_gen == self._game_gen:
                        self._result = result
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("AsyncCoach error: %s", exc)
                with self._lock:
                    self.errors += 1
            finally:
                with self._lock:
                    self._in_flight = False

        threading.Thread(target=_worker, daemon=True).start()
        return True
