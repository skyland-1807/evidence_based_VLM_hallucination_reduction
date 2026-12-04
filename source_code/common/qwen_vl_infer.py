# Summary: Shared Qwen2.5-VL frame sampling and generation helpers.

"""Device selection, PyAV frame sampling, and frozen-model generation.

Baseline and evidence-prefix runners import from here instead of coupling to
any single benchmark smoke script.
"""

from __future__ import annotations

import re
from pathlib import Path

import av
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from common.paths import project_root


MODEL_DIR = project_root() / "model" / "Qwen2.5-VL-3B-Instruct"

# Analysis setting used by the frozen Qwen2.5-VL-3B baselines.
NUM_FRAMES = 32
MAX_PIXELS = 640 * 480
MAX_NEW_TOKENS = 32


def choose_device() -> tuple[str, torch.dtype]:
    """Pick the fastest device that this machine can actually use.

    Intel Arc graphics are reached through torch.xpu, not CUDA.
    If the XPU runtime is missing, fall back to the CPU.
    """
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def _even_frame_count(total_frames: int, num_frames: int) -> int:
    """Pick an even frame count that Qwen2.5-VL can group in pairs."""
    target = min(num_frames, total_frames)
    target = max(2, target - (target % 2))
    return target


def sample_frames(video_path: Path, num_frames: int) -> tuple[list[Image.Image], float]:
    """Read a clip with PyAV and keep an even number of frames.

    Args:
        video_path: Path to the video file.
        num_frames: Target number of frames (forced even, at least 2).

    Returns:
        Sampled PIL frames and the source FPS.
    """
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    source_fps = float(stream.average_rate) if stream.average_rate else 1.0
    total_frames = sum(1 for _ in container.decode(stream))
    container.close()
    if total_frames <= 0:
        raise RuntimeError(f"no frames decoded from {video_path}")

    if total_frames == 1:
        container = av.open(str(video_path))
        stream = container.streams.video[0]
        only_frame = next(container.decode(stream)).to_image()
        container.close()
        return [only_frame, only_frame], source_fps

    target = _even_frame_count(total_frames, num_frames)
    indexes = [
        round(i * (total_frames - 1) / (target - 1))
        for i in range(target)
    ]
    wanted = set(indexes)
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    kept: dict[int, Image.Image] = {}
    for index, frame in enumerate(container.decode(stream)):
        if index in wanted:
            kept[index] = frame.to_image()
    container.close()
    missing = [index for index in indexes if index not in kept]
    if missing:
        raise RuntimeError(f"failed to sample frames {missing} from {video_path}")
    return [kept[index] for index in indexes], source_fps


def build_messages(
    frames: list[Image.Image],
    source_fps: float,
    question: str,
    max_pixels: int = MAX_PIXELS,
    answer_instruction: str | None = None,
) -> list[dict]:
    """Build the chat turn that Qwen2.5-VL expects for one video question."""
    if answer_instruction is None:
        prompt = f"{question} Answer with yes or no only."
    elif answer_instruction == "":
        prompt = question.rstrip()
    else:
        prompt = question.rstrip() + "\n" + answer_instruction
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": frames,
                    "sample_fps": source_fps,
                    "raw_fps": source_fps,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


def parse_yes_no(text: str) -> str:
    """Keep the first yes/no token so a short extra phrase still counts."""
    match = re.search(r"\b(yes|no)\b", text.strip(), flags=re.IGNORECASE)
    if match is None:
        return "unparsed"
    return match.group(1).lower()


def generate_from_frames(
    model,
    processor,
    device: str,
    frames: list[Image.Image],
    source_fps: float,
    question: str,
    max_pixels: int = MAX_PIXELS,
    answer_instruction: str | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    """Ask one question about frames that have already been sampled."""
    messages = build_messages(
        frames,
        source_fps,
        question,
        max_pixels=max_pixels,
        answer_instruction=answer_instruction,
    )
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    fps = video_kwargs.get("fps", source_fps)
    if isinstance(fps, (list, tuple)):
        fps = fps[0] if fps else source_fps
    inputs = processor(
        text=[prompt_text],
        images=image_inputs,
        videos=video_inputs,
        fps=float(fps),
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    trimmed = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    answer = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    del inputs, generated_ids, trimmed
    if device == "xpu":
        torch.xpu.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return answer
