from pathlib import Path
import os
import json
import shutil
import tempfile
import polars as pl

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# External / project-specific dependencies
from sam2.build_sam import build_sam2_video_predictor_hf
from sam2.sam2_video_predictor import SAM2VideoPredictor

# Local utilities (adjust module paths as needed)
from bird_cv.segmentation.visualize import (
    show_points,
    show_mask,
    vizualize_segmentations,
)
from bird_cv.segmentation.smooth import smooth_masks
from bird_cv.segmentation.utils import calculate_iou
from bird_cv.core.ids import parse_raw_video_path
from bird_cv.segmentation.frames import extract_all_frames


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for serializing NumPy arrays."""

    def default(self, obj):
        """Converts unsupported objects into JSON-serializable formats.

        Args:
            obj (Any): The object to serialize.
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def get_camera_sam_config(
    sam_model_id: str,
    video_base_path: Path,
    camera_id: str,
    video_id: str,
    guess_prompts: dict[str, dict],
    ann_frame_idx: int = 0,
    winner: bool = False,
    output_config_path: Path | None = None,
    return_video_segments: bool = False,
    output_segment_path: Path | None = None,
) -> None:
    """Generates and optionally saves SAM2 segmentation prompts for a camera.

    This function loads a SAM2 model and applies a set of candidate segmentation
    prompts (points and labels) to a specific frame of a video. It visualizes the
    resulting masks and points for manual inspection, allowing the user to assess
    whether the prompts produce satisfactory segmentation.

    If the provided prompts are deemed correct (``winner=True``), the function
    saves them as a JSON configuration file for future use.

    Args:
        sam_model_id (str): Hugging Face Hub model id for the SAM2 checkpoint
            (e.g. "facebook/sam2.1-hiera-large"), downloaded and cached
            automatically on first use.
        video_base_path (Path): Base directory containing video frame folders
            organized by camera and video IDs.
        camera_id (str): Identifier for the camera (used to locate the video
            directory and name the output file).
        video_id (str): Identifier for the specific video (subdirectory of the
            camera directory containing frames).
        guess_prompts (dict[str, dict]): Dictionary of candidate segmentation
            prompts. Each key represents an object (e.g., cage), and each value
            must contain:
                - "points": List of point coordinates.
                - "labels": List of labels corresponding to each point.
        ann_frame_idx (int, optional): Index of the frame on which to apply and
            visualize the prompts. Defaults to 0.
        winner (bool, optional): Whether the provided prompts are considered
            correct. If True, they will be saved to disk. Defaults to False.
        output_config_path (Path | None, optional): Directory where the configuration
            JSON file will be saved if ``winner`` is True. Required when
            ``winner=True``.
        return_video_segments (bool): Whether to return the segmentation arrays
            displayed when setting the initial SAM2 masks
        output_segment_path (Path | None, optional): Path to where segmentation masks
            are saved.

    Raises:
        ValueError: If ``winner`` is True but ``output_config_path`` is not provided.
            Likewise for return_video_segments and ``output_segment_path``
    """
    if winner and not output_config_path:
        raise ValueError(
            "output_config_path must be provided if guess prompt is the winner for that camera"
        )

    if return_video_segments and not output_segment_path:
        raise ValueError(
            "output_segment_path must be provided if wanting to return the segmentation masks"
        )

    # We only need a cpu to load segment the very first frame
    predictor = build_sam2_video_predictor_hf(sam_model_id, device="cpu")

    # Load in data
    video_path = video_base_path / camera_id / video_id
    inference_state = predictor.init_state(video_path=str(video_path))

    # To be safe
    predictor.reset_state(inference_state)

    # Setup exploratory vizualization
    frame_names = [
        p for p in os.listdir(video_path) if os.path.splitext(p)[-1] in [".jpg"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    plt.figure(figsize=(9, 6))
    plt.title(f"frame {ann_frame_idx}")
    plt.imshow(Image.open(os.path.join(video_path, frame_names[ann_frame_idx])))

    for ii, (cage, prompt) in enumerate(guess_prompts.items()):
        ann_obj_id = ii
        points = prompt["points"]
        labels = prompt["labels"]

        # Attempt segmentation
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=ann_obj_id,
            points=points,
            labels=labels,
        )

        # Visualize the results
        show_points(points, labels, plt.gca())
        show_mask(
            (out_mask_logits[-1] > 0.0).cpu().numpy(), plt.gca(), obj_id=ann_obj_id
        )

    if return_video_segments:
        assert output_segment_path is not None
        video_segments = {}
        video_segments[ann_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
        save_video_segments(
            output_path=output_segment_path, video_segments=video_segments
        )

    if winner:
        assert output_config_path is not None
        # Save json config
        output_config_path.mkdir(exist_ok=True, parents=True)
        with open(output_config_path / f"{camera_id}.json", "w") as f:
            json.dump(guess_prompts, f, cls=NumpyEncoder)


def find_segment_boundaries(
    video_segments: dict[int, dict[int, np.ndarray]],
    iou_threshold: float = 0.90,
) -> list[int]:
    """Find frame indices where a new stable segment begins.

    Computes per-cage IoU between consecutive frames. When the minimum
    IoU across all cages drops below ``iou_threshold``, a disruption is
    detected and a new segment starts at that frame.

    Args:
        video_segments: Nested dict mapping frame_idx → {obj_id → mask array}.
        iou_threshold: Minimum IoU below which a disruption is declared.
            Defaults to 0.90.

    Returns:
        Sorted list of frame indices that begin a new segment. Always
        includes frame 0.
    """
    frames = sorted(video_segments.keys())
    if not frames:
        return []

    boundaries = [frames[0]]
    for i in range(1, len(frames)):
        prev, curr = frames[i - 1], frames[i]
        ious = [
            calculate_iou(
                video_segments[prev][obj_id].squeeze(),
                video_segments[curr][obj_id].squeeze(),
            )
            for obj_id in video_segments[prev]
            if obj_id in video_segments[curr]
        ]
        if not ious or min(ious) < iou_threshold:
            boundaries.append(curr)

    return boundaries


def keyframe_segments(
    video_segments: dict, iou_threshold: float
) -> tuple[dict, list[int]]:
    """Smooth SAM2 masks, drop the reference frame (frame 0) and find segments.

    Args:
        video_segments: :func:`set_sam_and_predict` output, frame 0 being the
            frame the prompts were drawn on.
        iou_threshold: See :func:`find_segment_boundaries`.

    Returns:
        The smoothed masks renumbered from 0, and the first frame of each
        stable segment.
    """
    video_segments = smooth_masks(video_segments=video_segments)
    video_segments.pop(0)
    video_segments = {ii: value for ii, value in enumerate(video_segments.values())}
    boundaries = find_segment_boundaries(
        video_segments=video_segments, iou_threshold=iou_threshold
    )
    return video_segments, boundaries


def save_keyframe_segments(
    output_path: Path,
    video_segments: dict[int, dict[int, np.ndarray]],
    boundaries: list[int],
) -> None:
    """Save one keyframe mask per stable segment and a segment index file.

    For each segment, saves the mask from the boundary frame (first frame
    after a disruption) as ``{segment_idx}_segmentation.json``. Also writes
    a ``segment_index.json`` mapping each segment index to its ``start`` and
    ``end`` frame numbers, so downstream code can look up the correct mask
    for any given frame.

    Args:
        output_path: Path to the output JSON file (parent directory and naming
            convention are derived from this).
        video_segments: Nested dict mapping frame_idx → {obj_id → mask array}.
        boundaries: Segment boundary frame indices as returned by
            :func:`find_segment_boundaries`.
    """
    frames = sorted(video_segments.keys())
    output_path.parent.mkdir(exist_ok=True, parents=True)

    # Build and save the segment index
    segment_index = {}
    for seg_idx, start_frame in enumerate(boundaries):
        end_frame = (
            boundaries[seg_idx + 1] - 1 if seg_idx + 1 < len(boundaries) else frames[-1]
        )
        segment_index[str(seg_idx)] = {"start": start_frame, "end": end_frame}

    with (output_path.parent / "segment_index.json").open("w") as f:
        json.dump(segment_index, f)

    # Save the keyframe mask for each segment
    for seg_idx, start_frame in enumerate(boundaries):
        frame_output = output_path.parent / f"{seg_idx}_{output_path.name}"
        with frame_output.open("w") as f:
            json.dump(video_segments[start_frame], f, cls=NumpyEncoder)


def set_sam_and_predict(
    sam_model_id: str,
    data_path: Path,
    config_path: Path,
    device: str = "cpu",
    *,
    predictor: SAM2VideoPredictor | None = None,
) -> dict[int, dict[int, np.ndarray]]:
    """Initializes a SAM2 video predictor, applies segmentation prompts, and
    generates mask predictions for objects in a video.

    Args:
        sam_model_id (str): Hugging Face Hub model id for the SAM2 checkpoint
            (e.g. "facebook/sam2.1-hiera-large"), downloaded and cached
            automatically on first use.
        data_path (Path): Path to the input video or directory of frames to be
            processed by the predictor.
        config_path (Path): Path to a JSON file containing segmentation prompts.
            The file should map object identifiers (e.g., cage names) to a dict
            with keys:
                - "points": List of point coordinates for prompting.
                - "labels": List of labels corresponding to each point.
        device (str, optional): Device to run inference on (e.g., "cpu", "cuda").
            Defaults to "cpu".
        predictor: An already-built SAM2 video predictor to reuse (e.g.
            across sampled frames of a video), instead of building one from
            ``sam_model_id`` on ``device``.

    Returns:
        dict[int, dict[int, np.ndarray]]: A nested dictionary containing predicted
            masks. The outer dictionary maps frame indices to inner dictionaries,
            which map object IDs to their corresponding mask arrays (as NumPy arrays).
    """
    # Load the frames into the sam2 model
    if predictor is None:
        predictor = build_sam2_video_predictor_hf(sam_model_id, device=device)
    inference_state = predictor.init_state(video_path=str(data_path))

    # Load in the config
    with config_path.open("r") as f:
        segmenation_config = json.load(f)

    # Now set the sam2 model
    for ii, (cage, prompt) in enumerate(segmenation_config.items()):
        ann_obj_id = ii
        points = prompt["points"]
        labels = prompt["labels"]

        # Attempt segmentation
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=ann_obj_id,
            points=points,
            labels=labels,
        )

    # Let's try to display
    # run propagation throughout the video and collect the results in a dict
    video_segments = {}  # video_segments contains the per-frame segmentation results
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
        inference_state
    ):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }

    return video_segments


def save_video_segments(
    output_path: Path,
    video_segments: dict[int, dict[int, np.ndarray]],
    save_off_frame: bool = False,
) -> None:
    """Saves video segmentation results to disk in JSON format.

    Args:
        output_path (Path): Path to the output JSON file where segmentation
            results will be saved.
        video_segments (dict[int, dict[int, np.ndarray]]): Nested dictionary
            containing segmentation results. The outer dictionary maps frame
            indices to inner dictionaries, which map object IDs to their
            corresponding segmentation masks (NumPy arrays).
        save_off_frames (bool): Whether to instead save the mask of each frame separately
    """
    (output_path.parent).mkdir(exist_ok=True, parents=True)
    if save_off_frame:
        for frame_idx, frame_segments in video_segments.items():
            frame_output = output_path.parent / f"{frame_idx}_{output_path.name}"
            with frame_output.open("w") as f:
                json.dump(frame_segments, f, cls=NumpyEncoder)
    else:
        with output_path.open("w") as f:
            json.dump(video_segments, f, cls=NumpyEncoder)


def segment(
    config_path: Path,
    x0_frame_path: Path,
    y_video_path: Path,
    sam_model_id: str,
    output_path: Path,
    device: str = "cpu",
    visualize: bool = False,
    vis_frame_stride: int = 100,
    iou_threshold: float = 0.85,
) -> None:
    """Runs an end-to-end video segmentation pipeline using SAM2.

    Propagates SAM2 masks across all frames, detects disruptions (occlusions,
    camera artifacts) via per-cage IoU between consecutive frames, and saves
    one keyframe mask per stable segment rather than every frame. A
    ``segment_index.json`` is written alongside the masks mapping each segment
    index to its start/end frame range.

    Args:
        config_path (Path): Path to a JSON configuration file containing
            segmentation prompts (points and labels per object).
        x0_frame_path (Path): Path to the initial frame image used to seed
            segmentation (will be renamed to "00000.jpg").
        y_video_path (Path): Path to the input video from which frames will be
            extracted and segmented.
        sam_model_id (str): Hugging Face Hub model id for the SAM2 checkpoint
            (e.g. "facebook/sam2.1-hiera-large"), downloaded and cached
            automatically on first use.
        output_path (Path): Path where the segmentation results will be saved
            (JSON format, one file per keyframe segment).
        device (str, optional): Device to run inference on (e.g., "cpu", "cuda").
            Defaults to "cpu".
        visualize (bool): Whether to display the predicted segmentations.
        vis_frame_stride (int): If displaying the predicted segmentations, this
            parameter controls the stride between visualized frames.
        iou_threshold (float): Minimum IoU between consecutive frames before a
            new segment is declared. Defaults to 0.85.
    """

    # Get a directory to temporarily store the frames
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Move the x0_frame in the temperary directory
        shutil.copy(x0_frame_path, temp_path)

        # Rename this to frame 0
        shutil.move(temp_path / x0_frame_path.name, temp_path / "00000.jpg")

        # Extract the frames from the desired video into the same directory
        shutil.copytree(y_video_path, temp_path, dirs_exist_ok=True)

        # Set segmentation model and predict
        video_segments = set_sam_and_predict(
            sam_model_id=sam_model_id,
            data_path=temp_path,
            config_path=config_path,
            device=device,
        )

        # Drop the config frame; find disruption boundaries
        (temp_path / "00000.jpg").unlink()
        video_segments, boundaries = keyframe_segments(video_segments, iou_threshold)
        # Save one keyframe mask per segment
        save_keyframe_segments(
            output_path=output_path,
            video_segments=video_segments,
            boundaries=boundaries,
        )

        # Visualize segmentations
        if visualize:
            vizualize_segmentations(
                video_dir=temp_path,
                video_segments=video_segments,
                vis_frame_stride=vis_frame_stride,
            )


def run_segment(
    segmentation_configs_path: Path,
    sam_model_id: str,
    split_guidance_path: Path,
    segmentations_path: Path,
    videos_path: Path,
) -> None:
    """Run SAM2 cage segmentation for every video in the split guidance.

    For each video, extracts target frames to a temporary directory and runs
    ``segment`` to produce a ``segmentation.json`` under
    ``segmentations_path/{camera_id}/{video_id}/``. Skips videos whose
    segmentation output already exists.

    Args:
        segmentation_configs_path: Root directory of per-camera SAM2 config
            files and reference frames, structured as
            ``configs/{camera_id}.json`` and ``frames/{camera_id}/{video_id}/``.
        sam_model_id: Hugging Face Hub model id for the SAM2 checkpoint (e.g.
            "facebook/sam2.1-hiera-large"), downloaded and cached
            automatically on first use.
        split_guidance_path: Path to the split guidance parquet supplying
            ``video_path`` and ``target_frames`` columns.
        segmentations_path: Root directory where segmentation outputs will be
            written, structured as ``{camera_id}/{video_id}/segmentation.json``.
        videos_path: Root directory containing the source video files.
    """
    split_guidance = pl.read_parquet(split_guidance_path)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        for video_str, target_frames in split_guidance.select(
            "video_path", "target_frames"
        ).to_numpy():
            camera_id, video_id = parse_raw_video_path(video_str)
            video_name = Path(video_str).name
            print(f"  Segmenting {camera_id}/{video_id}")

            frame_store_path = temp_path / camera_id / video_id
            frame_store_path.mkdir(exist_ok=True, parents=True)
            extract_all_frames(
                video_path=videos_path / camera_id / video_name,
                output_path=frame_store_path,
                frames=target_frames,
            )

            cam_pred_path = (
                segmentations_path / camera_id / video_id / "segmentation.json"
            )
            if not cam_pred_path.exists():
                train_video_id = next(
                    iter((segmentation_configs_path / "frames" / camera_id).glob("*/"))
                ).name
                segment(
                    config_path=sam2_config_path(segmentation_configs_path, camera_id),
                    x0_frame_path=segmentation_configs_path
                    / "frames"
                    / camera_id
                    / train_video_id
                    / "00001.jpg",
                    y_video_path=frame_store_path,
                    sam_model_id=sam_model_id,
                    output_path=cam_pred_path,
                    device="cuda",
                    visualize=False,
                )


def sam2_config_path(segmentation_configs_path: Path, camera_id: str) -> Path:
    """Path of a camera's SAM2 prompt config."""
    return segmentation_configs_path / "configs" / f"{camera_id}.json"


def sam2_reference_frame(segmentation_configs_path: Path, camera_id: str) -> Path:
    """Path of the frame a camera's SAM2 prompts were drawn on.

    The first video folder (sorted) under ``frames/{camera_id}/``, frame
    ``00001.jpg``. ``run_segment`` keeps its own filesystem-order lookup so
    Label Studio media stays unchanged (ADR 0002); the two agree whenever a
    camera has one reference folder.

    Raises:
        FileNotFoundError: If the camera has no reference frame folder.
    """
    frames_dir = segmentation_configs_path / "frames" / camera_id
    video_dirs = sorted(p for p in frames_dir.glob("*/") if p.is_dir())
    if not video_dirs:
        raise FileNotFoundError(f"No SAM2 reference frame folder in {frames_dir}")
    return video_dirs[0] / "00001.jpg"
