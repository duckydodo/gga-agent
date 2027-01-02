"""V9 subtraction baseline, API 1.3 sequence/refusal audit, and [GGA_TELEM] unit tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_RAW = _REPO_ROOT / "data" / "raw"
for _p in (_REPO_ROOT, _DATA_RAW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gga.protocol import Action, Observation, tools as gga_tools  # noqa: E402
from src.actor_tier1 import FastActor  # noqa: E402
from src.agent_main import Agent  # noqa: E402
from src.perception import CanvasCropper, FrameTelemetry  # noqa: E402
from src.protocol_guard import sanitize_action  # noqa: E402


def test_default_flags_off(monkeypatch) -> None:
    monkeypatch.delenv("GGA_ENABLE_COACH", raising=False)
    monkeypatch.delenv("GGA_ENABLE_UNSTICK", raising=False)
    monkeypatch.delenv("GGA_ENABLE_GAMEOVER_RETRY", raising=False)
    agent = Agent()
    assert agent.enable_coach is False
    assert agent.enable_unstick is False
    assert agent.enable_gameover_retry is False


def test_sequence_api13_validation_preserves_valid_steps() -> None:
    tools = gga_tools(800, 600)
    obs = Observation(image=b"", elapsed_s=5.0, info={"width": 800, "height": 600})
    act = Action(
        tool="sequence",
        params={
            "steps": [
                {"keys": ["ArrowRight"], "buttons": ["left"], "x": 100, "y": 200, "duration_ms": 150},
                {"keys": ["Space"], "duration_frames": 3},
            ]
        },
    )
    san = sanitize_action(act, obs, tools)
    assert san.tool == "sequence"
    steps = san.params["steps"]
    assert steps[0]["keys"] == ["ArrowRight"]
    assert steps[0]["buttons"] == ["left"]
    assert steps[0]["x"] == 100 and steps[0]["y"] == 200
    assert steps[0]["duration_ms"] == 150
    assert steps[1]["keys"] == ["Space"]
    assert steps[1]["duration_frames"] == 3


def test_fast_actor_viewport_fallback_and_refusal_feedback() -> None:
    tools = gga_tools(1280, 720)
    actor = FastActor(url="http://127.0.0.1:1/v1/chat/completions", timeout_s=0.1)
    cropper = CanvasCropper()
    tel = FrameTelemetry()
    # width/height omitted from obs.info -> must fall back to tool bounds (1280x720)
    obs = Observation(
        image=b"",
        elapsed_s=20.0,
        info={"description": "Puzzle", "controls": "Arrows"},
        last_action={"ok": False, "error": "unknown key 'Turbo'"},
    )
    payload = actor.build_payload(obs, tools, None, cropper, tel)
    sys_msg = payload["messages"][0]["content"]
    user_text = payload["messages"][1]["content"][0]["text"]
    assert "1280x720" in sys_msg
    assert "LAST_REFUSAL: unknown key 'Turbo'" in user_text


def test_gga_telem_single_line_json_on_flush_and_new_game(capsys) -> None:
    actor = FastActor(url="http://127.0.0.1:1/v1/chat/completions", timeout_s=0.05)
    agent = Agent(actor=actor)
    tools = gga_tools(640, 480)

    # Game 1
    obs1 = Observation(
        image=b"",
        elapsed_s=20.0,
        info={"width": 640, "height": 480, "game_id": "g_one"},
        last_action={"ok": False, "error": "bad param x"},
    )
    agent.step(obs1, tools)
    obs1b = Observation(
        image=b"",
        elapsed_s=20.2,
        info={"width": 640, "height": 480, "game_id": "g_one"},
        last_action={"ok": False, "error": "bad param x"},
    )
    agent.step(obs1b, tools)

    # Game 2 start triggers flush of Game 1
    obs2 = Observation(
        image=b"",
        elapsed_s=0.0,
        info={"width": 640, "height": 480, "game_id": "g_two"},
        last_action={},
    )
    agent.step(obs2, tools)
    # Explicit flush for Game 2
    agent.flush_telemetry()

    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[GGA_TELEM] ")]
    assert len(err_lines) == 2

    g1 = json.loads(err_lines[0][len("[GGA_TELEM] ") :])
    assert g1["game_idx"] == 1
    assert g1["game_id"] == "g_one"
    assert g1["steps"] == 2
    assert g1["refused_count"] == 2
    assert g1["top_errors"] == [["bad param x", 2]]
    assert "llm_ms_p50" in g1 and "llm_ms_p95" in g1
    assert g1["coach_installs"] == 0 and g1["coach_crashes"] == 0 and g1["coach_steps"] == 0

    g2 = json.loads(err_lines[1][len("[GGA_TELEM] ") :])
    assert g2["game_idx"] == 2
    assert g2["game_id"] == "g_two"
    assert g2["steps"] == 1


def test_three_games_edge_case_last_action_and_telem_never_raises(capsys) -> None:
    import math
    from types import SimpleNamespace

    actor = FastActor(url="http://127.0.0.1:1/v1/chat/completions", timeout_s=0.05)
    agent = Agent(actor=actor)
    tools = gga_tools(640, 480)

    # Game 1: None last_action + dict with ok=False, error=None
    agent.step(Observation(image=b"", elapsed_s=1.0, info={"width": 640, "height": 480, "game_id": "g1"}, last_action=None), tools)
    agent.step(Observation(image=b"", elapsed_s=1.2, info={"width": 640, "height": 480, "game_id": "g1"}, last_action={"ok": False, "error": None}), tools)

    # Game 2: game_id change without elapsed_s reset + SimpleNamespace(ok=False, error="ns_err")
    agent.step(Observation(image=b"", elapsed_s=1.4, info={"width": 640, "height": 480, "game_id": "g2"}, last_action=SimpleNamespace(ok=False, error="ns_err")), tools)

    # Game 3: elapsed_s reset + missing game_id + NaN elapsed_s
    agent.step(Observation(image=b"", elapsed_s=0.0, info={"width": 640, "height": 480}, last_action={}), tools)
    agent.step(Observation(image=b"", elapsed_s=math.nan, info={"width": 640, "height": 480}, last_action={"ok": False, "error": "nan_turn"}), tools)
    agent.flush_telemetry()

    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[GGA_TELEM] ")]
    assert len(lines) == 3
    parsed = [json.loads(ln[len("[GGA_TELEM] ") :]) for ln in lines]
    assert parsed[0]["game_id"] == "g1" and parsed[0]["refused_count"] == 1
    assert parsed[0]["top_errors"] == [["refused", 1]]
    assert parsed[1]["game_id"] == "g2" and parsed[1]["refused_count"] == 1
    assert parsed[1]["top_errors"] == [["ns_err", 1]]
    assert parsed[2]["game_id"] == "hidden" and parsed[2]["steps"] == 2

    # Sabotage record_action -> Agent.step() must NEVER raise
    def boom(*_args, **_kwargs):
        raise RuntimeError("telem_boom")

    agent._game_telem.record_action = boom  # type: ignore[method-assign]
    act = agent.step(Observation(image=b"", elapsed_s=2.0, info={"width": 640, "height": 480}), tools)
    assert act is not None
