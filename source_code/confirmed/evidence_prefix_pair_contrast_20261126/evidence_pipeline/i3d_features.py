# Summary: Extract two-stream I3D features for ActionFormer (16f / stride 4).

"""On-the-fly I3D feature extraction matching ActionFormer THUMOS protocol.

Protocol (Zhang et al. / ActionFormer README):
  - clip length: 16 frames
  - stride: 4 frames
  - RGB + Flow streams concatenated → 2048-d vectors
  - one feature vector every 4/fps seconds

Uses the Kinetics I3D weights under model/ActionFormer/i3d_weights/ and the
vendored network in model/ActionFormer/i3d_src/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common.paths import project_root


ACTIONFORMER_ROOT = project_root() / "model" / "ActionFormer"
I3D_SRC = ACTIONFORMER_ROOT / "i3d_src"
I3D_WEIGHTS = ACTIONFORMER_ROOT / "i3d_weights"
RGB_CKPT = I3D_WEIGHTS / "i3d_rgb.pt"
FLOW_CKPT = I3D_WEIGHTS / "i3d_flow.pt"

CLIP_LEN = 16
FEAT_STRIDE = 4
CROP_SIZE = 224


def _ensure_i3d_importable() -> None:
    root = str(ACTIONFORMER_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_i3d(modality: str, device: str) -> torch.nn.Module:
    _ensure_i3d_importable()
    from i3d_src.i3d_net import I3D

    ckpt = RGB_CKPT if modality == "rgb" else FLOW_CKPT
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing I3D weights: {ckpt}")
    model = I3D(num_classes=400, modality=modality, dropout_prob=0, name=modality)
    state = torch.load(str(ckpt), map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _decode_rgb_uint8(video_path: Path) -> tuple[np.ndarray, float]:
    """Return frames as uint8 RGB array (T,H,W,3) and fps."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 25.0
    frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    container.close()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return np.stack(frames, axis=0), fps


def _resize_short_side(frame: np.ndarray, short: int = 256) -> np.ndarray:
    h, w = frame.shape[:2]
    if min(h, w) == short:
        return frame
    if h < w:
        nh, nw = short, int(round(w * short / h))
    else:
        nh, nw = int(round(h * short / w)), short
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)


def _center_crop(frame: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    h, w = frame.shape[:2]
    y0 = max(0, (h - size) // 2)
    x0 = max(0, (w - size) // 2)
    return frame[y0 : y0 + size, x0 : x0 + size]


def _prep_rgb_clip(frames: np.ndarray) -> torch.Tensor:
    """frames: (T,H,W,3) uint8 → (1,3,T,224,224) in [-1,1]."""
    cropped = []
    for frame in frames:
        img = _resize_short_side(frame, 256)
        img = _center_crop(img, CROP_SIZE)
        cropped.append(img.astype(np.float32) / 127.5 - 1.0)
    arr = np.stack(cropped, axis=0)  # T,H,W,3
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)
    return tensor


def _dense_flow_stack(frames: np.ndarray) -> np.ndarray:
    """Compute Farneback flow pairs → (T-1,H,W,2) float32."""
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    flows = []
    for i in range(len(grays) - 1):
        flow = cv2.calcOpticalFlowFarneback(
            grays[i],
            grays[i + 1],
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        flows.append(flow.astype(np.float32))
    if not flows:
        h, w = frames[0].shape[:2]
        return np.zeros((1, h, w, 2), dtype=np.float32)
    return np.stack(flows, axis=0)


def _prep_flow_clip(flow_frames: np.ndarray) -> torch.Tensor:
    """flow_frames: (T,H,W,2) → (1,2,T,224,224) in [-1,1] after clamp."""
    cropped = []
    for flow in flow_frames:
        # Resize each channel like RGB short-side resize.
        fx = _resize_short_side(flow[..., 0], 256)
        fy = _resize_short_side(flow[..., 1], 256)
        stacked = np.stack([fx, fy], axis=-1)
        stacked = _center_crop(stacked, CROP_SIZE)
        stacked = np.clip(stacked, -20.0, 20.0) / 20.0
        cropped.append(stacked.astype(np.float32))
    arr = np.stack(cropped, axis=0)  # T,H,W,2
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)
    return tensor


@torch.inference_mode()
def extract_i3d_features(
    video_path: Path,
    *,
    device: str | None = None,
    clip_len: int = CLIP_LEN,
    feat_stride: int = FEAT_STRIDE,
    use_flow: bool = True,
) -> dict[str, Any]:
    """Extract ActionFormer-compatible I3D features for one video.

    Args:
        video_path: Input mp4.
        device: Torch device; auto-selects xpu/cuda/cpu.
        clip_len: Frames per I3D window (ActionFormer uses 16).
        feat_stride: Frame stride between windows (ActionFormer uses 4).
        use_flow: If True, run flow stream and concat to 2048-d.

    Returns:
        Dict with feats (T,2048) float32 numpy, fps, duration_sec, feat_stride,
        num_frames (clip_len).
    """
    if device is None:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    frames, fps = _decode_rgb_uint8(Path(video_path))
    n = frames.shape[0]
    duration_sec = float(n / max(fps, 1e-6))
    if n < 2:
        raise RuntimeError(f"video too short for I3D: {video_path}")

    rgb_model = _load_i3d("rgb", device)
    flow_model = _load_i3d("flow", device) if use_flow else None
    flows = _dense_flow_stack(frames) if use_flow else None

    # Pad temporally so the last window is covered.
    pad_n = max(0, clip_len - n)
    if pad_n:
        frames = np.concatenate([frames, np.repeat(frames[-1:], pad_n, axis=0)], axis=0)
        if flows is not None:
            flows = np.concatenate([flows, np.repeat(flows[-1:], pad_n, axis=0)], axis=0)
        n = frames.shape[0]

    feats: list[np.ndarray] = []
    for start in range(0, n - clip_len + 1, feat_stride):
        rgb_clip = frames[start : start + clip_len]
        rgb_tensor = _prep_rgb_clip(rgb_clip).to(device)
        rgb_feat = rgb_model(rgb_tensor, features=True)  # (1,1024)
        if use_flow and flow_model is not None and flows is not None:
            # Flow clip: use clip_len pairs ending at start+clip_len.
            flow_end = min(start + clip_len, flows.shape[0])
            flow_start = max(0, flow_end - clip_len)
            flow_clip = flows[flow_start:flow_end]
            if flow_clip.shape[0] < clip_len:
                pad = np.repeat(flow_clip[-1:], clip_len - flow_clip.shape[0], axis=0)
                flow_clip = np.concatenate([flow_clip, pad], axis=0)
            flow_tensor = _prep_flow_clip(flow_clip).to(device)
            flow_feat = flow_model(flow_tensor, features=True)
            feat = torch.cat([rgb_feat, flow_feat], dim=1)
        else:
            # RGB-only fallback: duplicate stream to keep 2048-d interface.
            feat = torch.cat([rgb_feat, rgb_feat], dim=1)
        feats.append(feat.squeeze(0).detach().cpu().numpy().astype(np.float32))

    if not feats:
        raise RuntimeError(f"failed to extract I3D features from {video_path}")

    feat_mat = np.stack(feats, axis=0)  # T, 2048
    return {
        "feats": feat_mat,
        "fps": float(fps),
        "duration_sec": duration_sec,
        "feat_stride": int(feat_stride),
        "num_frames": int(clip_len),
        "video_path": str(Path(video_path).resolve()),
    }
