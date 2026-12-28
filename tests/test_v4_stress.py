"""Adversarial fuzz tests, temporal strip, game-over retry, and V4 notebook AST verification."""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Observation, tools as gga_tools  # noqa: E402
from scripts.generate_kaggle_v4_notebook import generate_notebook  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.control_loop import game_over_retry_probe  # noqa: E402
from src.perception import FrameTelemetry, build_motion_overlay_or_strip  # noqa: E402


def _string_keys(value: Any) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            assert isinstance(k, str), f"non-string key: {k!r}"
            _string_keys(v)
    elif isinstance(value, list):
        for item in value:
            _string_keys(item)


def test_temporal_motion_strip_dimensions() -> None:
    prev = np.zeros((480, 640, 3), dtype=np.uint8)
    curr = np.full((480, 640, 3), (100, 150, 200), dtype=np.uint8)
    strip = build_motion_overlay_or_strip(prev, curr, max_dim=960, divider_px=2)
    assert strip.ndim == 3
    assert strip.shape[1] <= 960
    assert strip.shape[1] > curr.shape[1] * 0.5
    # Fallback on None returns curr unchanged
    assert build_motion_overlay_or_strip(None, curr) is curr


def test_game_over_retry_probe_respects_tools() -> None:
    tel = FrameTelemetry()
    tel.consecutive_static_ticks = 3
    obs = Observation(image=b"", elapsed_s=30.0, info={"width": 640, "height": 480})

    # No big jump -> None
    assert game_over_retry_probe(obs, tel, saw_big_jump=False) is None
    # Big jump + static + elapsed > 15s -> retry action
    a = game_over_retry_probe(obs, tel, saw_big_jump=True, allowed_tools={"click", "press_key", "skip"})
    assert a is not None and a.tool in ("click", "press_key")
    # Keyboard-only -> never emits click
    a_kb = game_over_retry_probe(obs, tel, saw_big_jump=True, allowed_tools={"press_key", "skip"})
    assert a_kb is not None and a_kb.tool == "press_key"


def test_adversarial_fuzz_50_turns() -> None:
    rng = random.Random(12345)
    actor = FastActor(url="http://127.0.0.1:1/v1/chat/completions", timeout_s=0.1)
    agent = Agent(actor=actor, enable_coach=False)
    resolutions = [(320, 240), (1280, 720), (500, 500)]

    for turn in range(50):
        w, h = rng.choice(resolutions)
        kind = rng.choice(["empty", "corrupt", "truncated", "valid"])
        if kind == "empty":
            img_bytes = b""
        elif kind == "corrupt":
            img_bytes = b"\xff\xd8\xff\x00garbage" * 4
        elif kind == "truncated":
            ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), dtype=np.uint8))
            assert ok
            raw = buf.tobytes()
            img_bytes = raw[: len(raw) // 2]
        else:
            arr = np.full((h, w, 3), rng.randint(0, 255), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", arr)
            assert ok
            img_bytes = buf.tobytes()

        elapsed = 0.0 if rng.random() < 0.15 else turn * 0.3
        all_tools = gga_tools(w, h)
        tool_mode = rng.choice(["empty", "kb", "mouse", "all"])
        if tool_mode == "empty":
            tools = []
        elif tool_mode == "kb":
            tools = [t for t in all_tools if t.name in ("press_key", "skip")]
        elif tool_mode == "mouse":
            tools = [t for t in all_tools if t.name in ("click", "skip")]
        else:
            tools = all_tools

        obs = Observation(
            image=img_bytes,
            elapsed_s=elapsed,
            info={"width": w, "height": h, "description": None, "controls": None},
            frames=[],
            held={},
            program_left_s=0.0,
            last_action={} if rng.random() < 0.2 else {"ok": rng.choice([True, False])},
        )
        action = agent.step(obs, tools)
        _string_keys(action.params)
        _string_keys(action.meta)
        rt = json.loads(json.dumps({"tool": action.tool, "params": action.params, "meta": action.meta}))
        allowed = {t.name for t in tools}
        assert rt["tool"] == "skip" or rt["tool"] in allowed


def test_kaggle_v4_notebook_ast_and_bytes_smoke() -> None:
    out_repo, _out_dl = generate_notebook()
    nb = json.loads(out_repo.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 3
    for idx, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] == "code"
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx + 1}.py")
    cell3_src = "".join(nb["cells"][2]["source"])
    assert "buf.getvalue()" in cell3_src
    assert 'predict({"ping": True})' in cell3_src
