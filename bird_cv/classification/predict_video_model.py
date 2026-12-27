"""Windowed video-classifier inference: load a model and predict behavior per frame."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from bird_cv.classification.backbones import get_backbone, pixel_values
from bird_cv.classification.types import FramePrediction
from bird_cv.core.precision import autocast


class VideoWindowDataset(Dataset):
    """Sliding windows over in-memory frames, for inference.

    Yields ``num_frames``-frame windows with the given stride. Each item
    includes the processed pixel values and the window's start frame index
    for mapping predictions back to frames.

    Args:
        frames: RGB frames, in order.
        processor: The model's HuggingFace image or video processor.
        num_frames: Number of frames per window. Must match the model's input size.
        stride: Step size between consecutive windows in frames.
        cover_tail: If True, add one final window ending on the last frame
            when the stride leaves trailing frames uncovered, so every frame
            of a video at least ``num_frames`` long gets a vote.
    """

    def __init__(
        self,
        frames: Sequence[np.ndarray],
        processor: Any,
        num_frames: int = 16,
        stride: int = 8,
        *,
        cover_tail: bool = False,
    ) -> None:
        self.frames = list(frames)

        self.processor = processor
        self.num_frames = num_frames
        self.start_frames = list(range(0, len(self.frames) - num_frames + 1, stride))
        last_start = len(self.frames) - num_frames
        if cover_tail and self.start_frames and self.start_frames[-1] != last_start:
            self.start_frames.append(last_start)

    def __len__(self) -> int:
        return len(self.start_frames)

    def __getitem__(self, idx: int) -> dict:
        start = self.start_frames[idx]
        window = self.frames[start : start + self.num_frames]
        return {
            "pixel_values": pixel_values(self.processor, window),
            "start_frame": start,
        }


def load_video_model(
    model_path: str,
    num_frames: int = 16,
    input_size: int = 224,
    backbone: str = "videomae",
) -> tuple[Any, Any, torch.device, dict]:
    """Load a fine-tuned video classifier and its processor for inference.

    Args:
        model_path: Path to the fine-tuned weights.
        num_frames: Number of frames per window the processor expects. Defaults to 16.
        input_size: Side in px of the frames; must match the checkpoint.
        backbone: Classifier kind, see
            :func:`~bird_cv.classification.backbones.get_backbone`.

    Returns:
        Tuple of ``(model, processor, device, id_to_label)``, with the model
        already moved to ``device`` and set to eval mode.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = get_backbone(backbone)
    model = bb.fine_tuned(model_path, num_frames, input_size).to(dev)
    processor = bb.processor(model_path, num_frames, input_size)
    model.eval()
    id_to_label = model.config.id2label
    return model, processor, dev, id_to_label


def _predict_frame_votes(
    frames: Sequence[np.ndarray],
    model: Any,
    processor: Any,
    dev: torch.device,
    num_frames: int = 16,
    stride: int = 8,
    batch_size: int = 4,
    *,
    cover_tail: bool = True,
    precision: str = "fp32",
) -> list[list[int]]:
    """Run windowed inference and collect per-frame class-id votes.

    Slides a ``num_frames``-frame window across the frames and classifies
    each window.

    Args:
        frames: RGB frames, in order.
        model: Loaded classification model, already on ``dev``.
        processor: The model's HuggingFace image or video processor.
        dev: Device the model is loaded on.
        num_frames: Frames per window. Must match the model's input size.
            Defaults to 16.
        stride: Step size between consecutive windows in frames. Defaults to 8.
        batch_size: Dataloader batch size for windowed inference. Defaults to 4.
        cover_tail: See :class:`VideoWindowDataset`.
        precision: See :func:`~bird_cv.core.precision.autocast`.

    Returns:
        List with one entry per video frame, each a list of the class ids
        voted for that frame by every window covering it (empty if no
        window covers that frame).
    """
    ds = VideoWindowDataset(
        frames, processor, num_frames, stride, cover_tail=cover_tail
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Collect per-window predictions alongside their start frames
    window_preds: list[tuple[int, int]] = []
    with torch.no_grad(), autocast(precision):
        for batch in loader:
            outputs = model(batch["pixel_values"].to(dev))
            pred_ids = outputs.logits.argmax(dim=-1).cpu().tolist()
            start_frames = batch["start_frame"].tolist()
            window_preds.extend(zip(start_frames, pred_ids))

    # Majority vote across all windows that cover each frame
    total_frames = len(ds.frames)
    frame_votes: list[list[int]] = [[] for _ in range(total_frames)]
    for start, pred_id in window_preds:
        for f in range(start, min(start + num_frames, total_frames)):
            frame_votes[f].append(pred_id)

    return frame_votes


def predict_frame_list(
    frames: Sequence[np.ndarray],
    model: Any,
    processor: Any,
    dev: torch.device,
    id_to_label: dict,
    num_frames: int = 16,
    stride: int = 8,
    batch_size: int = 4,
    *,
    cover_tail: bool = True,
    precision: str = "fp32",
) -> list[FramePrediction]:
    """Windowed inference over in-memory RGB frames, one row per frame.

    Args:
        frames: RGB frames, in order.
        model: Loaded classification model, already on ``dev``.
        processor: The model's HuggingFace image or video processor.
        dev: Device the model is loaded on.
        id_to_label: Mapping from predicted class id to label name.
        num_frames: Frames per window. Defaults to 16.
        stride: Step size between consecutive windows. Defaults to 8.
        batch_size: Dataloader batch size. Defaults to 4.
        cover_tail: Add a final window ending on the last frame (see
            :class:`VideoWindowDataset`). Defaults to True, so every frame
            of an input at least ``num_frames`` long is labeled.
        precision: See :func:`~bird_cv.core.precision.autocast`.

    Returns:
        One :class:`FramePrediction` per input frame, ``frame`` being its
        0-indexed position in ``frames``.
    """
    frame_votes = _predict_frame_votes(
        frames,
        model,
        processor,
        dev,
        num_frames,
        stride,
        batch_size,
        cover_tail=cover_tail,
        precision=precision,
    )
    return _votes_to_predictions(frame_votes, id_to_label)


def _votes_to_predictions(
    frame_votes: list[list[int]], id_to_label: dict
) -> list[FramePrediction]:
    """Majority-vote each frame's window votes into a :class:`FramePrediction`."""
    predictions: list[FramePrediction] = []
    for frame, votes in enumerate(frame_votes):
        if not votes:
            predictions.append(FramePrediction(frame=frame, label=None, confidence=0.0))
            continue
        pred_id, count = Counter(votes).most_common(1)[0]
        predictions.append(
            FramePrediction(
                frame=frame,
                label=id_to_label[pred_id],
                confidence=count / len(votes),
            )
        )

    return predictions


@dataclass
class VideoClassifier:
    """:class:`~bird_cv.inference.protocols.FrameClassifier` backed by a video model.

    Attributes:
        model_path: Path to the fine-tuned weights.
        num_frames: Frames per window. Must match the model's input size.
        stride: Step size between consecutive windows in frames.
        batch_size: Dataloader batch size for windowed inference.
        input_type: Media it was trained on: bird crops, or whole cage
            frames squared to ``input_size`` px.
        input_size: Side in px of its bird crops or squared cage frames.
        backbone: Classifier kind, see
            :func:`~bird_cv.classification.backbones.get_backbone`.
        precision: See :func:`~bird_cv.core.precision.autocast`.
    """

    model_path: str
    num_frames: int = 16
    stride: int = 8
    batch_size: int = 4
    input_type: Literal["bbox_crop", "cage"] = "bbox_crop"
    input_size: int = 224
    backbone: str = "videomae"
    precision: str = "fp32"

    def __post_init__(self) -> None:
        autocast(self.precision)  # reject a bad value before loading
        self.model, self.processor, self.device, self.id_to_label = load_video_model(
            self.model_path, self.num_frames, self.input_size, self.backbone
        )

    def predict_frames(self, frames: Sequence[np.ndarray]) -> list[FramePrediction]:
        """Classify in-memory RGB frames; see :func:`predict_frame_list`."""
        return predict_frame_list(
            frames=frames,
            model=self.model,
            processor=self.processor,
            dev=self.device,
            id_to_label=self.id_to_label,
            num_frames=self.num_frames,
            stride=self.stride,
            batch_size=self.batch_size,
            precision=self.precision,
        )
