# Summary: Download ActionFormer THUMOS checkpoint and I3D RGB weights.

"""Fetch ActionFormer assets into E:/Essay/model/ActionFormer/.

Tries several mirrors because Google Drive is often unreachable in CN.
"""

from __future__ import annotations

import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

# Ensure source_code is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import project_root


ROOT = project_root() / "model" / "ActionFormer"
CKPT_DIR = ROOT / "ckpt"
I3D_DIR = ROOT / "i3d_weights"
RELEASE = ROOT / "actionformer_release"

# Official ActionFormer pretrained package (Google Drive).
GDRIVE_PRETRAINED_ID = "1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY"

# Community HF mirror of a THUMOS ActionFormer checkpoint (fallback only).
HF_FALLBACK_REPO = "tinanaphtali/actionformer-thumos14-i3d"
HF_FALLBACK_FILE = "checkpoint_ema.pth.tar"

# piergiaj / deepmind-style I3D RGB Kinetics weights (common public mirror).
I3D_RGB_CANDIDATES = [
    # Hugging Face mirrors of commonly used I3D RGB weights.
    (
        "hf",
        "py-mmscore/i3d-weights",
        "rgb_imagenet.pt",
    ),
]


def _download_url(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=timeout) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def try_gdrive_pretrained(dest_zip: Path) -> bool:
    """Download official pretrained zip via gdown."""
    try:
        import gdown
    except ImportError:
        print("[download] gdown not installed")
        return False
    url = f"https://drive.google.com/uc?id={GDRIVE_PRETRAINED_ID}"
    print(f"[download] trying Google Drive pretrained -> {dest_zip}")
    try:
        gdown.download(url, str(dest_zip), quiet=False)
        return dest_zip.is_file() and dest_zip.stat().st_size > 1_000_000
    except Exception as exc:  # noqa: BLE001
        print(f"[download] Google Drive failed: {exc}")
        return False


def try_hf_fallback(dest_file: Path) -> bool:
    """Download a THUMOS ActionFormer checkpoint from Hugging Face / hf-mirror."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    # Prefer China mirror when set by the user; default to official hub.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[download] huggingface_hub not installed")
        return False
    print(f"[download] trying HF {HF_FALLBACK_REPO}/{HF_FALLBACK_FILE}")
    try:
        path = hf_hub_download(
            repo_id=HF_FALLBACK_REPO,
            filename=HF_FALLBACK_FILE,
            local_dir=str(dest_file.parent),
        )
        src = Path(path)
        if src.resolve() != dest_file.resolve():
            shutil.copy2(src, dest_file)
        return dest_file.is_file() and dest_file.stat().st_size > 1_000_000
    except Exception as exc:  # noqa: BLE001
        print(f"[download] HF fallback failed: {exc}")
        return False


def unpack_pretrained_zip(zip_path: Path) -> Path | None:
    """Unpack official zip and return path to epoch_*.pth.tar if found."""
    extract_dir = CKPT_DIR / "thumos_i3d_reproduce"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(CKPT_DIR)
    # Official layout may nest thumos_i3d_reproduce/
    candidates = list(CKPT_DIR.rglob("epoch_*.pth.tar"))
    if not candidates:
        candidates = list(CKPT_DIR.rglob("*.pth.tar"))
    if not candidates:
        return None
    best = sorted(candidates)[-1]
    target = CKPT_DIR / "epoch_034.pth.tar"
    if best.resolve() != target.resolve():
        shutil.copy2(best, target)
    return target


def ensure_release_cloned() -> None:
    if RELEASE.is_dir() and (RELEASE / "libs").is_dir():
        print(f"[download] release present: {RELEASE}")
        return
    import subprocess

    RELEASE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/happyharrycn/actionformer_release.git",
            str(RELEASE),
        ]
    )


def download_i3d_weights() -> tuple[Path | None, Path | None]:
    """Download Kinetics I3D RGB/Flow weights from video_features mirrors."""
    I3D_DIR.mkdir(parents=True, exist_ok=True)
    rgb = I3D_DIR / "i3d_rgb.pt"
    flow = I3D_DIR / "i3d_flow.pt"
    base = (
        "https://raw.githubusercontent.com/v-iashin/video_features/"
        "master/models/i3d/checkpoints"
    )
    for name, dest in (("i3d_rgb.pt", rgb), ("i3d_flow.pt", flow)):
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            print(f"[download] I3D already present: {dest}")
            continue
        url = f"{base}/{name}"
        print(f"[download] {url}")
        try:
            _download_url(url, dest, timeout=300)
            print(f"[download] saved {dest} ({dest.stat().st_size} bytes)")
        except Exception as exc:  # noqa: BLE001
            print(f"[download] failed {name}: {exc}")
    return (
        rgb if rgb.is_file() else None,
        flow if flow.is_file() else None,
    )


def download_config_yaml() -> None:
    """Ensure thumos_i3d.yaml exists under ckpt/."""
    dest = CKPT_DIR / "thumos_i3d.yaml"
    if dest.is_file():
        return
    src = RELEASE / "configs" / "thumos_i3d.yaml"
    if src.is_file():
        shutil.copy2(src, dest)


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_release_cloned()
    download_config_yaml()

    official_ckpt = CKPT_DIR / "epoch_034.pth.tar"
    fallback_ckpt = CKPT_DIR / "checkpoint_ema.pth.tar"
    zip_path = CKPT_DIR / "thumos_pretrained.zip"

    if not official_ckpt.is_file():
        if try_gdrive_pretrained(zip_path):
            unpacked = unpack_pretrained_zip(zip_path)
            print(f"[download] official ckpt: {unpacked}")
        else:
            print("[download] official Google Drive unreachable; trying HF fallback")
            if try_hf_fallback(fallback_ckpt):
                print(
                    "[download] WARNING: using community HF checkpoint "
                    f"({HF_FALLBACK_REPO}), not the official epoch_034 package."
                )
            else:
                print("[download] FAILED to obtain any ActionFormer checkpoint")
    else:
        print(f"[download] official ckpt already present: {official_ckpt}")

    rgb, flow = download_i3d_weights()
    print(f"[download] I3D RGB: {rgb}")
    print(f"[download] I3D Flow: {flow}")
    print("[download] done")


if __name__ == "__main__":
    main()
