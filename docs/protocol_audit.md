# GGA Protocol & Compatibility Audit

Audited directly from `data/raw/gga/protocol.py`, `data/raw/gga/game.py`, `data/raw/games.json`, `data/raw/kit/wheels/`, and `data/raw/kaggle_evaluation/README.md`.

## 1. Core Constants (`gga/protocol.py`)

- `API_VERSION = "1.3"`
- `MAX_HOLD_MS = 10_000` (10 s)
- `MAX_STEPS = 200` (max steps in a `sequence` action)
- `MAX_KEYS = 8` (max simultaneous keys held, including already-held keys)
- `HISTORY_FRAMES = 8` (max frames in `obs.history`)
- `BUTTONS = ("left", "middle", "right")`
- Lockstep timing (`gga.lockstep`): 20 fps, grid point every 4 frames (200 ms decision grid).
- Watchdog: a program's last state stays held for `10 s` (`watchdog_frames`) after it ends unless a reply changes it (`skip` does not extend it), then everything is released.

## 2. Exact Dataclasses (`gga/protocol.py`)

### `Observation` (`@dataclass(slots=True)`)
| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `image` | `bytes` | required | Raw JPEG bytes at viewport size (`info["width"] x info["height"]`). |
| `elapsed_s` | `float` | required | Game seconds since this game's episode started; resets near `0` on a new game. |
| `info` | `dict[str, Any]` | `field(default_factory=dict)` | Game brief dict (NOT an object/namespace). Keys: `description`, `controls`, `remaining_s`, `width`, `height`, `fps`, `grid_frames`, `watchdog_frames`, `max_keys`, `max_steps`. Published sample games also include `game_id`, `title`, `genre`. |
| `frames` | `list[tuple[float, bytes]]` | `field(default_factory=list)` | `(elapsed_s, jpeg_bytes)` since previous grid point; last is `image`. |
| `held` | `dict[str, Any]` | `field(default_factory=dict)` | `{"keys": [...], "buttons": [...], "pointer": [x, y] or None}`. |
| `program_left_s` | `float` | `0.0` | Seconds of running program remaining. |
| `last_action` | `dict[str, Any]` | `field(default_factory=dict)` | Result of previous reply (`{}` before first): `tool`, `ok`, `error`, `received_frame`, `run_frame`, `wall_latency_s`, `frame`, optional `replaced`, `dropped`, and local-only `notice`. |
| `frame` | `int \| None` | `None` | Episode frame index shown by `obs.image`. |
| `program` | `list[dict[str, Any]]` | `field(default_factory=list)` | Running program entries: `{"keys", "buttons", "x", "y", "start_frame", "end_frame"}`. |
| `history` | `list[tuple[float, bytes]]` | `field(default_factory=list)` | Up to `HISTORY_FRAMES` (8) evenly spread `(elapsed_s, jpeg_bytes)` frames since previous observation. |

### `Action` (`@dataclass(slots=True)`)
```python
@dataclass(slots=True)
class Action:
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
```
`meta` is logged and never sent to the game. `params` and `meta` must contain only JSON-serializable values.

### `ToolSpec` (`@dataclass(slots=True)`)
```python
@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
```

## 3. Game-Reset Signal

**Use `obs.elapsed_s` (float), NOT `obs.info.remaining_s` (dict key).**
- `obs.info` is a plain `dict`, so attribute access `obs.info.remaining_s` raises `AttributeError`.
- Per `Agent` protocol docstring (`gga/protocol.py` L306-L310):
  > One instance may play several games in a row (the evaluation service builds a single Agent for its whole run): a new game shows as `obs.elapsed_s` starting again near 0 (or, after a game that ended at its first observation, as the same `elapsed_s` with `last_action {}`).
- Therefore `detect_new_game(obs, prev_elapsed_s)` checks:
  - `prev_elapsed_s is None` (first ever observation), OR
  - `obs.elapsed_s < prev_elapsed_s`, OR
  - `obs.last_action == {}` (when `prev_elapsed_s` was already near 0).

## 4. `NAMED_KEYS` and Key Normalization

`NAMED_KEYS` is a `frozenset` of KeyboardEvent `.key`/`.code` names (Chromium US layout), including:
- Modifiers/nav: `Alt`, `AltGraph`, `AltLeft`, `AltRight`, `ArrowDown`, `ArrowLeft`, `ArrowRight`, `ArrowUp`, `Backspace`, `CapsLock`, `ContextMenu`, `Control`, `ControlLeft`, `ControlRight`, `Delete`, `End`, `Enter`, `Escape`, `Home`, `Insert`, `Meta`, `MetaLeft`, `MetaRight`, `PageDown`, `PageUp`, `Pause`, `PrintScreen`, `ScrollLock`, `Shift`, `ShiftLeft`, `ShiftRight`, `Space`, `Tab`.
- Digits: `Digit0`–`Digit9` (normalized to `"0"`–`"9"` by `normalize_key`).
- Letters: `KeyA`–`KeyZ` (normalized to `"a"`–`"z"` by `normalize_key`).
- Function keys: `F1`–`F12` (`normalize_key` also accepts `f1`–`f24`).
- Aliases in `_KEY_ALIASES`: `up`, `down`, `left`, `right`, `spacebar`, `return`, `esc`, `ctrl`, `del`.
- Typed whitespace in `_TYPED_KEYS`: `" "`/`"\xa0"` → `Space`, `"\t"` → `Tab`, `"\n"`/`"\r"`/`"\r\n"` → `Enter`.
- Printable ASCII characters `" "`..`"~"` are valid (uppercase letters normalized to lowercase; hold `Shift` for capitals).

## 5. Universal Tools (`protocol.tools(width, height)`)

| Tool | Required Params | Optional Params | Notes |
| --- | --- | --- | --- |
| `click` | `x`, `y` | `button` | Pointer clamped to `[0, w-1]` × `[0, h-1]`. |
| `move` | `x`, `y` | — | Moves/hovers pointer. |
| `drag` | `x`, `y`, `x2`, `y2` | `hold_ms`, `button` | Holds `hold_ms`, moves smoothly per frame, releases next frame. |
| `scroll` | `x`, `y`, `dy` | `dx` | `dx`, `dy` in `[-3000, 3000]`; refused if both 0 or `Control`/`Meta` held. |
| `press_key` | `key` | `hold_ms` | Holds `hold_ms` (1..10000 ms, default 100 ms) then releases. |
| `hold_keys` | `keys`, `duration_ms` | — | 1..8 keys, 1..10000 ms. |
| `key_down` | `key` | — | Holds until `key_up` or later program omits it (or 10 s watchdog). |
| `key_up` | `key` | — | Releases a key held by `key_down`. |
| `wait` | `duration_ms` | `release_inputs` | Replaces running program and waits. |
| `sequence` | `steps` | — | 1..200 steps. Each step: optional `keys` (≤8), `buttons` (≤3), `x`+`y` (dependentRequired), and **exactly one** of `duration_ms` (0..10000) or `duration_frames` (0..200). |
| `skip` | — | — | Leaves running program playing; does not extend watchdog. |

## 6. Timing & Tick Loop (`gga/game.py`)

- Game runs in lockstep at `20 fps`, decision grid every `4 frames` (`200 ms`).
- A reply counts as received at `max(run_frame, handed_run + floor(wall_latency_s * fps))` and takes effect at the next grid point after that frame.
- `skip` and refused replies (`last_action["ok"] == False`) leave the running program active.
- Replacing a program releases keys/buttons that the replaced program would have released.
- `last_action["notice"]` is populated only in local runs (not in the evaluation service).

## 7. Sample Games (`data/raw/games.json`)

Default viewport: `1600x1000`, default minutes: `10`.

| `game_id` | Title | Genre | Viewport | Scoring Metric (Ref) |
| --- | --- | --- | --- | --- |
| `asteroid_capitalist` | Asteroid Capitalist | Action | `1600x1000` (default) | `dollars` (max, 5760) |
| `blarglike` | Blarglike: Ascend. Detonate. Bloom. | Adventure | `1600x1000` (default) | `score` (max, 902, floor 1) |
| `cavebots` | Cavebots | Strategy | `1600x900` | `survival_seconds` (max, 600) |
| `off_line` | Off Line | Racing | `640x640` | `score` (max, 781) |

## 8. Compatibility & Kit Constraints

- `data/raw/kit/wheels/` bundles **`cp313`** (`greenlet-3.5.6-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl`), **`playwright-1.60.0`**, `pyee-13.0.1`, `typing_extensions-4.16.0`, `loguru-0.8.0`, `compressed_tensors-0.19.0`.
- Target Python compatibility for all `src/` code: **Python 3.10–3.13+** with `from __future__ import annotations`.
- Local environment: Fedora 44 with Python 3.15.2.
- `kaggle_evaluation` runs user submission code in a separate container communicating with the scoring container via `InferenceServer`; local testing uses `server.run(competition_data_folder=...)`.
- Repo path note: workspace is `/home/chitta/Projects/gga-agent` (capital `P`).
