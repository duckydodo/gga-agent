"""Parallel FUSE page-cache warmer for *.safetensors model shards."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB


def _read_chunk(path: Path, offset: int, size: int) -> int:
    total = 0
    with path.open("rb") as f:
        f.seek(offset)
        remaining = size
        while remaining > 0:
            data = f.read(min(remaining, 4 * 1024 * 1024))
            if not data:
                break
            total += len(data)
            remaining -= len(data)
    return total


def prefetch_model_dir(
    model_dir: str | Path,
    workers: int = 24,
    chunk_bytes: int = CHUNK_BYTES,
    dry_run: bool = False,
) -> dict[str, float]:
    """Read all *.safetensors files in parallel chunks to warm the Linux page cache."""
    root = Path(model_dir)
    if not root.exists():
        raise FileNotFoundError(f"model directory does not exist: {root}")

    shards = sorted(root.rglob("*.safetensors"))
    if not shards:
        print(f"No *.safetensors files found under {root}")
        return {"files": 0.0, "bytes": 0.0, "elapsed_s": 0.0, "mb_per_s": 0.0}

    tasks: list[tuple[Path, int, int]] = []
    total_expected = 0
    for shard in shards:
        size = shard.stat().st_size
        total_expected += size
        offset = 0
        while offset < size:
            tasks.append((shard, offset, min(chunk_bytes, size - offset)))
            offset += chunk_bytes

    if dry_run:
        gb = total_expected / (1024 ** 3)
        print(f"[dry-run] {len(shards)} shards, {len(tasks)} chunks, {gb:.3f} GiB total")
        return {"files": float(len(shards)), "bytes": float(total_expected), "elapsed_s": 0.0, "mb_per_s": 0.0}

    t0 = time.perf_counter()
    bytes_read = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futures = [ex.submit(_read_chunk, p, off, sz) for p, off, sz in tasks]
        for fut in as_completed(futures):
            bytes_read += fut.result()

    elapsed = max(1e-6, time.perf_counter() - t0)
    gb = bytes_read / (1024 ** 3)
    mb_per_s = (bytes_read / (1024 ** 2)) / elapsed
    print(f"Prefetched {len(shards)} shards: {gb:.3f} GiB in {elapsed:.2f}s ({mb_per_s:.1f} MB/s)")
    return {
        "files": float(len(shards)),
        "bytes": float(bytes_read),
        "elapsed_s": elapsed,
        "mb_per_s": mb_per_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm Linux page cache for *.safetensors shards.")
    parser.add_argument("--model-dir", required=True, help="Directory containing *.safetensors files.")
    parser.add_argument("--workers", type=int, default=24, help="Parallel reader thread count (default: 24).")
    parser.add_argument("--dry-run", action="store_true", help="List shards and sizes without reading bytes.")
    args = parser.parse_args()
    prefetch_model_dir(args.model_dir, workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
