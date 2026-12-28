"""Package src/ and a top-level agent.py wrapper into ~/Downloads/gga_agent_bundle.zip."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"

_AGENT_WRAPPER = '''"""Top-level Kaggle submission wrapper exposing Agent from src.agent_main."""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from src.agent_main import Agent  # noqa: E402,F401

__all__ = ["Agent"]
'''


def build_bundle(output_path: Path | None = None) -> Path:
    """Create the offline Kaggle zip bundle and verify isolated import + raw JPEG bytes step."""
    if output_path is None:
        output_path = Path.home() / "Downloads" / "gga_agent_bundle.zip"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    added: list[str] = []
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("agent.py", _AGENT_WRAPPER)
        added.append("agent.py")
        zf.writestr("src/__init__.py", "")
        added.append("src/__init__.py")
        for py in sorted(_SRC_DIR.glob("*.py")):
            if py.name == "__init__.py":
                continue
            arcname = f"src/{py.name}"
            zf.write(py, arcname)
            added.append(arcname)

    size_bytes = output_path.stat().st_size
    print(f"Built {output_path} ({size_bytes} bytes)")
    for name in added:
        print(f"  - {name}")

    # Verify isolated import + synthetic raw JPEG bytes Observation + fallback against closed port
    data_raw = str(_REPO_ROOT / "data" / "raw")
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(output_path, "r") as zf:
            zf.extractall(tmpdir)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["GGA_LLM_URL"] = "http://127.0.0.1:1/v1/chat/completions"
        check_code = (
            "import json, sys, cv2, numpy as np\n"
            f"sys.path.insert(0, {tmpdir!r})\n"
            f"sys.path.insert(0, {data_raw!r})\n"
            "from agent import Agent\n"
            "from gga.protocol import Observation, tools as gga_tools\n"
            "ok, buf = cv2.imencode('.jpg', np.zeros((120, 160, 3), dtype=np.uint8))\n"
            "assert ok\n"
            "obs = Observation(image=buf.tobytes(), elapsed_s=20.0, info={'width': 160, 'height': 120})\n"
            "a = Agent().step(obs, gga_tools(160, 120))\n"
            "def sk(v):\n"
            "    if isinstance(v, dict):\n"
            "        for k, x in v.items():\n"
            "            assert isinstance(k, str)\n"
            "            sk(x)\n"
            "    elif isinstance(v, list):\n"
            "        for x in v:\n"
            "            sk(x)\n"
            "sk(a.params)\n"
            "sk(a.meta)\n"
            "rt = json.loads(json.dumps({'tool': a.tool, 'params': a.params, 'meta': a.meta}))\n"
            "print('IMPORT_AND_BYTES_OK', rt['tool'])\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", check_code],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated import/bytes check failed:\n{proc.stderr}")
        print(f"Verified: {proc.stdout.strip()}")

    return output_path


if __name__ == "__main__":
    build_bundle()
