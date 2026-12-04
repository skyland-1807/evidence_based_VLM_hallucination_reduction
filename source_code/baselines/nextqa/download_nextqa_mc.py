# Summary: Download NExT-QA multiple-choice test data and shared videos from Hugging Face.

"""Download NExT-QA MC-only files for local baseline evaluation.

Source dataset: lmms-eval/NExTQA
Needed files:
  - MC/test-*.parquet   (8564 multiple-choice test questions)
  - videos.zip          (shared video archive used by MC)
  - README.md / .gitattributes

Open-ended files under OE/ are intentionally skipped.

Default mirror for mainland networks:

    HF_ENDPOINT=https://hf-mirror.com

Run:

    python source_code/baselines/nextqa/download_nextqa_mc.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import os
import urllib.error
import urllib.request
import zipfile
from datetime import datetime

from huggingface_hub import hf_hub_download, hf_hub_url, list_repo_files


PROJECT_ROOT = project_root()
OUT_DIR = PROJECT_ROOT / "dataset" / "NExT-QA"
REPO_ID = "lmms-eval/NExTQA"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
EXPECTED_VIDEOS_BYTES = 6485377200
CHUNK_SIZE = 8 * 1024 * 1024

# MC annotations plus the shared video archive. Never pull OE/*.
ALLOW_PREFIXES = (
    "MC/",
    "videos.zip",
    "README.md",
    ".gitattributes",
)


def configure_hub() -> str:
    """Force online mode and prefer the China mirror unless already set."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT).rstrip("/")
    os.environ["HF_ENDPOINT"] = endpoint
    return endpoint


def wanted(path: str) -> bool:
    """Keep only MC annotations, videos, and tiny metadata files."""
    return any(path == prefix or path.startswith(prefix) for prefix in ALLOW_PREFIXES)


def append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def download_videos_zip(destination: Path, log_path: Path, max_attempts: int = 40) -> Path:
    """Resume-capable HTTP download for the large shared video archive.

    huggingface_hub can stall on this ~6.5 GB LFS/Xet object through the
    mirror, so byte-range requests are used instead. Transient read timeouts
    are retried from the last written byte.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == EXPECTED_VIDEOS_BYTES:
        append_log(log_path, f"skip videos.zip; already complete ({EXPECTED_VIDEOS_BYTES} bytes)")
        return destination

    url = hf_hub_url(REPO_ID, "videos.zip", repo_type="dataset")
    temporary = destination.with_suffix(destination.suffix + ".partial")
    for attempt in range(1, max_attempts + 1):
        existing = temporary.stat().st_size if temporary.is_file() else 0
        if existing > EXPECTED_VIDEOS_BYTES:
            temporary.unlink()
            existing = 0
        if existing == EXPECTED_VIDEOS_BYTES:
            break

        headers = {}
        mode = "wb"
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
            print(
                f"resuming videos.zip from byte {existing} "
                f"(attempt {attempt}/{max_attempts})",
                flush=True,
            )
        else:
            print(
                f"downloading videos.zip from {url} "
                f"(attempt {attempt}/{max_attempts})",
                flush=True,
            )

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open(
                mode
            ) as handle:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    written = temporary.stat().st_size
                    if written % (256 * 1024 * 1024) < CHUNK_SIZE:
                        pct = 100.0 * written / EXPECTED_VIDEOS_BYTES
                        print(
                            f"videos.zip {written}/{EXPECTED_VIDEOS_BYTES} ({pct:.1f}%)",
                            flush=True,
                        )
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
            append_log(log_path, f"RETRY videos.zip attempt={attempt} error={exc}")
            print(f"download interrupted: {exc}; will retry", flush=True)
            continue

        size = temporary.stat().st_size if temporary.is_file() else 0
        if size == EXPECTED_VIDEOS_BYTES:
            break
        print(
            f"videos.zip still incomplete ({size}/{EXPECTED_VIDEOS_BYTES}); retrying",
            flush=True,
        )

    size = temporary.stat().st_size if temporary.is_file() else 0
    if size != EXPECTED_VIDEOS_BYTES:
        raise RuntimeError(
            f"videos.zip incomplete after retries: got {size} bytes, "
            f"expected {EXPECTED_VIDEOS_BYTES}"
        )
    temporary.replace(destination)
    append_log(log_path, f"OK videos.zip -> {destination} bytes={size}")
    return destination


def extract_videos(zip_path: Path, target_dir: Path, log_path: Path) -> Path:
    """Extract videos.zip once into dataset/NExT-QA/videos."""
    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / ".extract_ok"
    if marker.is_file():
        append_log(log_path, f"skip extract; marker exists: {marker}")
        return target_dir
    print(f"extracting {zip_path} -> {target_dir}", flush=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_dir)
    marker.write_text(
        f"extracted_from={zip_path.name}\ntime={datetime.now().isoformat()}\n",
        encoding="utf-8",
    )
    append_log(log_path, f"extracted videos into {target_dir}")
    return target_dir


def verify_mc(parquet_paths: list[Path]) -> int:
    """Confirm the MC test parquet is readable and non-empty."""
    import pyarrow.parquet as pq

    total = 0
    for path in parquet_paths:
        table = pq.read_table(path)
        total += table.num_rows
        required = {"question", "answer", "a0", "a1", "a2", "a3", "a4", "video", "type"}
        missing = required.difference(table.column_names)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if total < 1:
        raise ValueError("MC parquet contains zero rows")
    return total


def main() -> None:
    endpoint = configure_hub()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "_download_log.txt"
    append_log(log_path, f"START endpoint={endpoint} time={datetime.now().isoformat()}")

    print(f"repo: {REPO_ID}")
    print(f"out: {OUT_DIR}")
    print(f"endpoint: {endpoint}", flush=True)

    files = [path for path in list_repo_files(REPO_ID, repo_type="dataset") if wanted(path)]
    if not any(path.startswith("MC/") for path in files):
        raise FileNotFoundError("MC/ annotations were not listed in the remote repo")
    if "videos.zip" not in files:
        raise FileNotFoundError("videos.zip was not listed in the remote repo")

    small_files = [path for path in files if path != "videos.zip"]
    print(f"metadata/MC files: {len(small_files)}; plus videos.zip", flush=True)
    for index, relative in enumerate(small_files, start=1):
        print(f"[{index}/{len(small_files)}] {relative}", flush=True)
        local = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=relative,
            local_dir=str(OUT_DIR),
        )
        append_log(log_path, f"OK {relative} -> {local}")

    parquet_paths = sorted((OUT_DIR / "MC").glob("test-*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"no MC test parquet under {OUT_DIR / 'MC'}")
    n_rows = verify_mc(parquet_paths)
    print(f"MC test rows: {n_rows}", flush=True)

    zip_path = download_videos_zip(OUT_DIR / "videos.zip", log_path)
    video_dir = extract_videos(zip_path, OUT_DIR / "videos", log_path)
    # Count common video containers after extraction.
    video_files = [
        path
        for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mkv", ".webm", ".mov"}
    ]
    print(f"extracted video files: {len(video_files)}", flush=True)
    append_log(
        log_path,
        f"DONE mc_rows={n_rows} videos={len(video_files)} time={datetime.now().isoformat()}",
    )
    print("NExT-QA MC-only download finished.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        raise
