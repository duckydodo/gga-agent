"""Unit tests for scripts/prefetch_shards.py."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.prefetch_shards import prefetch_model_dir  # noqa: E402


def test_prefetch_shards_dry_run_and_read(tmp_path: Path) -> None:
    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    s1.write_bytes(b"a" * (512 * 1024))
    s2.write_bytes(b"b" * (256 * 1024))
    (tmp_path / "ignored.bin").write_bytes(b"c" * 1024)

    dry = prefetch_model_dir(tmp_path, workers=4, chunk_bytes=128 * 1024, dry_run=True)
    assert dry["files"] == 2.0
    assert dry["bytes"] == float(768 * 1024)

    real = prefetch_model_dir(tmp_path, workers=4, chunk_bytes=128 * 1024, dry_run=False)
    assert real["files"] == 2.0
    assert real["bytes"] == float(768 * 1024)
    assert real["mb_per_s"] > 0.0
