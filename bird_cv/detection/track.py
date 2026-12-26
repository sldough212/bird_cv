"""Bare-video YOLO tracking, independent of any Label Studio task/project.

Factored out of ``bird_cv.client.post_bbox_predictions.get_yolo_predictions``,
which wraps this same tracking call per Label Studio task and reshapes the
result into ``videorectangle`` prediction regions. This module skips that
wrapping entirely so a single cage video can be tracked on its own -- e.g.
as the detection step of a single-video inference pipeline, with the raw
per-frame boxes written out directly as an intermediate evaluation artifact.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.trackers.track import on_predict_start

from bird_cv.detection.types import Detection


def track_video(
    video_path: Path | str,
    model_path: Path | str,
    tracker_path: Path | str,
    conf: float = 0.05,
    iou: float = 0.70,
    max_det: int = 1,
) -> list[Detection]:
    """Run YOLO tracking over a single video and return per-frame boxes.

    Args:
        video_path: Path to the video to track (e.g. a cropped per-cage
            video).
        model_path: Path to the YOLO model weights (e.g. a ``.pt`` file).
        tracker_path: Path to the tracker config (e.g. ``tracker.yaml``)
            passed to ``model.track``.
        conf: Confidence threshold passed to ``model.track``. Defaults to
            0.05 to match the Label Studio prediction path.
        iou: NMS IoU threshold passed to ``model.track``. Defaults to 0.70.
        max_det: Maximum detections per frame passed to ``model.track``.
            Defaults to 1 (at most one bird per cage).

    Returns:
        One :class:`Detection` per tracked box per frame it appears in,
        in frame order. Frames with no detection contribute no entries.
    """
    model = YOLO(str(model_path))
    model_names = model.names

    results = model.track(
        str(video_path),
        stream=True,
        conf=conf,
        iou=iou,
        max_det=max_det,
        tracker=str(tracker_path),
    )

    detections: list[Detection] = []
    for frame_idx, result in enumerate(results):
        detections.extend(_result_detections(result, frame_idx, model_names))

    return detections


def _result_detections(
    result: Results, frame_idx: int, model_names: dict[int, str]
) -> list[Detection]:
    """Convert one frame's tracking result into :class:`Detection` rows.

    Untracked boxes (no ``id``) are dropped, matching the Label Studio path.
    """
    data = result.boxes
    if data is None or not data.is_track:
        return []

    detections = []
    for i, track_id in enumerate(data.id.tolist()):
        x, y, w, h = data.xywhn[i].tolist()
        detections.append(
            Detection(
                frame=frame_idx,
                track_id=int(track_id),
                left=x - w / 2,
                top=y - h / 2,
                width=w,
                height=h,
                conf=float(data.conf[i]),
                label=model_names[int(data.cls[i])],
            )
        )
    return detections


def track_frames(
    model: YOLO,
    frames: Iterable[np.ndarray],
    tracker_path: Path | str,
    conf: float = 0.05,
    iou: float = 0.70,
    max_det: int = 1,
    half: bool = False,
    *,
    frame_offset: int = 0,
) -> list[Detection]:
    """Track in-memory frames, carrying tracker state across calls.

    Each frame goes through ``model.track(..., persist=True)``, so calling
    this repeatedly with the same ``model`` on consecutive chunks of one
    video continues the same tracks, as if the whole video had been passed
    to :func:`track_video`. Use a separate ``model`` per independent stream
    (e.g. one per cage).

    Args:
        model: Loaded YOLO model; owns the tracker state.
        frames: BGR frames, in order.
        tracker_path: Path to the tracker config (e.g. ``tracker.yaml``).
        conf: Confidence threshold passed to ``model.track``.
        iou: NMS IoU threshold passed to ``model.track``.
        max_det: Maximum detections per frame passed to ``model.track``.
        half: Run in fp16 (GPU only).
        frame_offset: Frame number of ``frames[0]``; added to every
            returned ``Detection.frame``.

    Returns:
        One :class:`Detection` per tracked box per frame, in frame order.
    """
    detections: list[Detection] = []
    for i, frame in enumerate(frames):
        result = model.track(
            frame,
            persist=True,
            conf=conf,
            iou=iou,
            max_det=max_det,
            half=half,
            tracker=str(tracker_path),
            verbose=False,
        )[0]
        detections.extend(_result_detections(result, frame_offset + i, model.names))
    return detections


class YoloFrameTracker:
    """Tracker state for one stream of frames, on a YOLO model it may share.

    Several trackers (e.g. one per cage) can share one loaded ``model``:
    each keeps its own Ultralytics tracker objects and swaps them onto the
    model's predictor while it tracks, so streams never mix.

    Args:
        model: Loaded YOLO model, possibly shared with other trackers.
        tracker_path: Path to the tracker config.
        conf: Confidence threshold passed to ``model.track``.
        iou: NMS IoU threshold passed to ``model.track``.
        max_det: Maximum detections per frame passed to ``model.track``.
        half: Run in fp16 (GPU only).
    """

    def __init__(
        self,
        model: YOLO,
        tracker_path: Path | str,
        conf: float = 0.05,
        iou: float = 0.70,
        max_det: int = 1,
        half: bool = False,
    ) -> None:
        self.model = model
        self.tracker_path = tracker_path
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.half = half
        self._trackers: list | None = None

    def track(self, frames: Iterable[np.ndarray], frame_offset: int) -> list[Detection]:
        """Track the next chunk of this stream; see :func:`track_frames`."""
        predictor = self.model.predictor
        if predictor is not None and hasattr(predictor, "trackers"):
            if self._trackers is None:
                # New stream on a model another stream used: fresh trackers
                on_predict_start(predictor, persist=False)
            else:
                predictor.trackers = self._trackers
        detections = track_frames(
            self.model,
            frames,
            self.tracker_path,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            half=self.half,
            frame_offset=frame_offset,
        )
        if self.model.predictor is not None:
            self._trackers = getattr(self.model.predictor, "trackers", None)
        return detections


@dataclass
class YoloDetector:
    """:class:`~bird_cv.inference.protocols.StreamingDetector` backed by a YOLO
    checkpoint.

    Attributes:
        model_path: Path to the YOLO model weights (e.g. a ``.pt`` file).
        tracker_path: Path to the tracker config (e.g. ``tracker.yaml``).
        conf: Confidence threshold passed to ``model.track``.
        iou: NMS IoU threshold passed to ``model.track``.
        max_det: Maximum detections per frame passed to ``model.track``.
        precision: ``"fp32"`` or ``"fp16"`` (Ultralytics has no bf16 mode).
    """

    model_path: Path | str
    tracker_path: Path | str
    conf: float = 0.05
    iou: float = 0.70
    max_det: int = 1
    precision: str = "fp32"
    _model: YOLO | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.precision not in ("fp32", "fp16"):
            raise ValueError(f"yolo precision {self.precision!r} must be fp32 or fp16")

    def frame_tracker(self) -> YoloFrameTracker:
        """Return a fresh tracker for one stream of in-memory frame chunks.

        All trackers from one detector share a single loaded model.
        """
        if self._model is None:
            self._model = YOLO(str(self.model_path))
        return YoloFrameTracker(
            model=self._model,
            tracker_path=self.tracker_path,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            half=self.precision == "fp16",
        )
