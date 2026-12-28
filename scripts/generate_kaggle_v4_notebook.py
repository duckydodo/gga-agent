"""Generate the clean, valid nbformat-4 Kaggle Version 4 submission notebook."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

CELL_1 = """# Cell 1: Fast parallel wheel copy + uv venv (Python 3.12) + writable JIT cache
import os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/jit_cache/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/jit_cache/inductor")
Path("/tmp/jit_cache/triton").mkdir(parents=True, exist_ok=True)
Path("/tmp/jit_cache/inductor").mkdir(parents=True, exist_ok=True)

wheel_dst = Path("/tmp/pr_wheels")
wheel_dst.mkdir(parents=True, exist_ok=True)

# Locate offline wheels dataset under /kaggle/input
wheel_srcs = list(Path("/kaggle/input").rglob("*.whl")) if Path("/kaggle/input").exists() else []
def _copy_whl(src: Path) -> None:
    target = wheel_dst / src.name
    if not target.exists():
        shutil.copy2(src, target)

if wheel_srcs:
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_copy_whl, wheel_srcs))
    print(f"Copied {len(wheel_srcs)} wheels to {wheel_dst}")

if not Path("/tmp/sgl_venv/bin/python").exists():
    subprocess.check_call(["uv", "venv", "--python", "3.12", "/tmp/sgl_venv"])
    print("Created /tmp/sgl_venv (Python 3.12)")
"""

CELL_2 = """# Cell 2: Launch local SGLang server with MODEL_PRESET switch + 1-shot vision smoke test
import base64, json, os, subprocess, time, urllib.request
from io import BytesIO
from pathlib import Path
from PIL import Image

MODEL_PRESET = os.environ.get("GGA_MODEL_PRESET", "qwen27b_fp8")  # "qwen27b_fp8" | "flash_next_autoround"
BOOT_DEADLINE_S = 720
PORT = int(os.environ.get("GGA_LLM_PORT", "30000"))

def _find_model_dir(preset: str) -> str:
    env_dir = os.environ.get("GGA_MODEL_DIR")
    if env_dir and Path(env_dir).exists():
        return env_dir
    for p in Path("/kaggle/input").glob("*"):
        if preset == "flash_next_autoround" and "flash" in p.name.lower():
            return str(p)
        if preset == "qwen27b_fp8" and ("qwen" in p.name.lower() or "27b" in p.name.lower()):
            return str(p)
    return "/kaggle/input/model"

MODEL_DIR = _find_model_dir(MODEL_PRESET)

extra_args = ["--disable-prefill-cuda-graph"]
if MODEL_PRESET == "flash_next_autoround":
    prefetch = Path("/kaggle/working/scripts/prefetch_shards.py")
    if prefetch.exists():
        subprocess.check_call(["python3", str(prefetch), "--model-dir", MODEL_DIR, "--workers", "24"])
    extra_args.append("--ple-offload-embedding")

cmd = [
    "/tmp/sgl_venv/bin/python", "-m", "sglang.launch_server",
    "--model-path", MODEL_DIR,
    "--port", str(PORT),
    "--host", "127.0.0.1",
    *extra_args,
]
server_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

deadline = time.monotonic() + BOOT_DEADLINE_S
url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ready = False
while time.monotonic() < deadline:
    try:
        with opener.open(f"http://127.0.0.1:{PORT}/health", timeout=2.0) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(2.0)
assert ready, f"SGLang server did not become healthy within {BOOT_DEADLINE_S}s"

# 1-shot vision smoke test
buf = BytesIO()
Image.new("RGB", (64, 64), (20, 120, 200)).save(buf, format="JPEG")
b64 = base64.b64encode(buf.getvalue()).decode("ascii")
payload = {
    "model": MODEL_DIR,
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": 'Return {"tool":"skip","params":{}}'},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}],
    "temperature": 0.0,
    "max_tokens": 32,
}
req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
with opener.open(req, timeout=30.0) as r:
    smoke = json.loads(r.read().decode("utf-8"))
print("VISION_SMOKE_OK", smoke["choices"][0]["message"]["content"][:80])
os.environ["GGA_LLM_URL"] = url
os.environ["GGA_LLM_MODEL"] = MODEL_DIR
"""

CELL_3 = """# Cell 3: Deploy gga-agent bundle, smoke-test raw JPEG bytes predict(), and run server
import json, os, shutil, sys, zipfile
from io import BytesIO
from pathlib import Path
from PIL import Image

os.environ.setdefault("GGA_ENABLE_COACH", "1")
os.environ.setdefault("GGA_TEMPORAL_STRIP", "1")

work_dir = Path("/kaggle/working")
bundle_candidates = list(Path("/kaggle/input").rglob("gga_agent_bundle.zip")) if Path("/kaggle/input").exists() else []
if bundle_candidates:
    with zipfile.ZipFile(bundle_candidates[0], "r") as zf:
        zf.extractall(work_dir)
    print(f"Extracted {bundle_candidates[0]} -> {work_dir}")
elif Path("/kaggle/input/gga-agent-bundle").exists():
    shutil.copytree("/kaggle/input/gga-agent-bundle", work_dir, dirs_exist_ok=True)

if str(work_dir) not in sys.path:
    sys.path.insert(0, str(work_dir))

from agent import Agent
from gga.protocol import Observation, tools as gga_tools

agent = Agent()

def predict(request):
    if isinstance(request, dict) and request.get("ping"):
        return {"ready": True}
    obs = Observation(
        image=request["image"],
        elapsed_s=float(request.get("elapsed_s", 0.0)),
        info=request.get("info", {"width": 640, "height": 480}),
        frames=request.get("frames", []),
        held=request.get("held", {}),
        program_left_s=float(request.get("program_left_s", 0.0)),
        last_action=request.get("last_action", {}),
        frame=request.get("frame"),
        program=request.get("program", []),
        history=request.get("history", []),
    )
    info = obs.info
    w = int(info.get("width", 640))
    h = int(info.get("height", 480))
    act = agent.step(obs, gga_tools(w, h))
    return {"tool": act.tool, "params": act.params, "meta": act.meta}

# Ping smoke test
assert predict({"ping": True}) == {"ready": True}

# Live smoke test using RAW JPEG bytes (buf.getvalue(), NOT base64 str)
buf = BytesIO()
Image.new("RGB", (160, 120), (40, 80, 160)).save(buf, format="JPEG")
raw_bytes = buf.getvalue()
reply = predict({"image": raw_bytes, "elapsed_s": 0.2, "info": {"width": 160, "height": 120}})
assert isinstance(reply["meta"], dict)
assert reply["meta"].get("guard") != "exception"
print("LIVE_BYTES_SMOKE_OK", json.dumps(reply))

# Start Kaggle evaluation server
import kaggle_evaluation.gga_inference_server as gga_srv
srv = gga_srv.GGAInferenceServer(predict)
srv.run()
"""


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in source.rstrip("\n").splitlines()],
    }


def generate_notebook() -> tuple[Path, Path]:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": [_code_cell(CELL_1), _code_cell(CELL_2), _code_cell(CELL_3)],
    }
    out_repo = _REPO_ROOT / "notebooks" / "gga_kaggle_v4.ipynb"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    out_repo.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")

    out_dl = Path.home() / "Downloads" / "gga_kaggle_v4.ipynb"
    out_dl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_repo, out_dl)
    print(f"Generated {out_repo} ({out_repo.stat().st_size} bytes)")
    print(f"Copied to {out_dl} ({out_dl.stat().st_size} bytes)")
    return out_repo, out_dl


if __name__ == "__main__":
    generate_notebook()
