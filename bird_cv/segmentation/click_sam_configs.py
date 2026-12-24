"""Click SAM2 cage prompts for each camera, on CPU.

Raw videos must be laid out as ``{camera}/{video}.{ext}``, the camera folder
naming its birds in cage order (``H14,I19,L24,I30``)::

    python -m bird_cv.segmentation.click_sam_configs frames VIDEOS FRAMES
    python -m bird_cv.segmentation.click_sam_configs click FRAMES ROOT
    python -m bird_cv.segmentation.click_sam_configs sheet FRAMES ROOT SHEET.png

``frames`` saves the first frame of each camera's middle, first and last video
as ``FRAMES/{camera}/{0,1,2}_{video}.jpg``; prompts are clicked on the middle one. ``click`` writes the configs that
:func:`bird_cv.inference.cages.check_sam2_configs` looks for under ``ROOT``,
skipping cameras that have one. ``sheet`` draws every camera's saved masks, and
the masks SAM2 tracks from them onto the other frames as inference would.
"""

import argparse
import json
import shutil
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from sam2.build_sam import build_sam2_video_predictor_hf
from sam2.sam2_video_predictor import SAM2VideoPredictor

from bird_cv.preprocessing.standardize import find_raw_videos, iter_canonical_frames
from bird_cv.segmentation.segment import (
    sam2_config_path,
    sam2_reference_frame,
    set_sam_and_predict,
)
from bird_cv.segmentation.smooth import smooth_masks

Prompt = dict[str, list]
"""One cage's ``{"points": [[x, y], ...], "labels": [1, 0, ...]}``, full-size pixels."""


def extract_check_frames(videos_path: Path, frames_path: Path) -> None:
    """Save the first frame of each camera's middle, first and last video (by name).

    Raises:
        ValueError: If a video isn't at ``{camera}/{video}.{ext}``.
    """
    videos = find_raw_videos(videos_path)
    extensions = (".mp4", ".avi", ".mov", ".mkv")
    found = {p for p in videos_path.rglob("*") if p.suffix.lower() in extensions}
    misplaced = found - set(videos)
    if misplaced or not videos:
        raise ValueError(
            f"Expected {videos_path}/{{camera}}/{{video}}.{{ext}}; "
            f"{len(videos)} videos match, these don't: {sorted(map(str, misplaced))}"
        )
    for camera in sorted({v.parent for v in videos}):
        own = [v for v in videos if v.parent == camera]
        picks = dict.fromkeys([own[len(own) // 2], own[0], own[-1]])
        for i, video in enumerate(picks):
            output = frames_path / camera.name / f"{i}_{video.stem}.jpg"
            output.parent.mkdir(parents=True, exist_ok=True)
            frame = next((f for _, f in iter_canonical_frames(video, [0])), None)
            if frame is None:
                print(f"WARNING: no frame read from {video}")
            else:
                cv2.imwrite(str(output), frame)


def mask_predictor(
    predictor: SAM2VideoPredictor, frame_path: Path
) -> Callable[[Prompt], np.ndarray]:
    """Encode a frame once; return a function from a cage's prompt to its mask.

    Each call resets SAM2 and prompts with all points at once, as inference
    does. Adding clicks one by one refines the previous mask instead and can
    end on a very different one.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        shutil.copy(frame_path, Path(temp_dir) / "00000.jpg")
        state = predictor.init_state(temp_dir)

    def predict(prompt: Prompt) -> np.ndarray:
        predictor.reset_state(state)
        _, _, logits = predictor.add_new_points_or_box(
            state, frame_idx=0, obj_id=0, **prompt
        )
        return (logits[0, 0] > 0).cpu().numpy()

    return predict


def tracked_masks(
    predictor: SAM2VideoPredictor,
    reference: Path,
    prompts: dict[int, Prompt],
    frame_path: Path,
) -> dict[int, np.ndarray]:
    """Masks by cage id that inference would start a chunk at ``frame_path`` with."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "config.json"
        config_path.write_text(json.dumps(prompts))
        shutil.copy(reference, Path(temp_dir) / "00000.jpg")
        shutil.copy(frame_path, Path(temp_dir) / "00001.jpg")
        segments = set_sam_and_predict(
            sam_model_id="",
            data_path=Path(temp_dir),
            config_path=config_path,
            predictor=predictor,
        )
    return dict(zip(prompts, smooth_masks(segments)[1].values()))


def draw_masks(ax: Axes, masks: dict[int, np.ndarray]) -> None:
    """Replace the masks on ``ax`` with tinted, outlined ones, coloured by cage id."""
    for artist in [*ax.images[1:], *ax.collections]:
        artist.remove()
    for cage_id, mask in masks.items():
        color = plt.get_cmap("tab10")(cage_id)[:3]
        ax.imshow(mask[..., None] * np.array([*color, 0.3]))
        if mask.any() and not mask.all():
            ax.contour(mask, [0.5], colors=[color], linewidths=1.5)


def show_frame(ax: Axes, frame_path: Path) -> None:
    """Show a frame with its name and size."""
    frame = plt.imread(frame_path)
    ax.imshow(frame)
    ax.set_autoscale_on(False)
    ax.set_title(f"{frame_path.stem} ({frame.shape[1]}x{frame.shape[0]})", fontsize=8)
    ax.axis("off")


class ClickWindow:
    """Window for one camera: click on the reference frame, track onto the others.

    Attributes:
        prompts: Prompt per bird, in cage order.
        saved: Whether the user finished the camera (rather than quitting).
    """

    def __init__(
        self,
        frame_paths: list[Path],
        prompts: dict[str, Prompt],
        predict: Callable[[Prompt], np.ndarray],
        track: Callable[[dict[int, Prompt], Path], dict[int, np.ndarray]],
        flag_path: Path,
    ) -> None:
        self.prompts = prompts
        self.frame_paths = frame_paths
        self.predict = predict
        self.track = track
        self.flag_path = flag_path
        self.current = 0
        self.saved = False
        self.confirm = False
        self.masks: dict[int, np.ndarray] = {}
        self.fig = plt.figure(figsize=(15, 8), layout="constrained")
        grid = self.fig.add_gridspec(2, 3)
        self.axes = [self.fig.add_subplot(grid[:, :2])]
        self.axes += [
            self.fig.add_subplot(grid[i, 2]) for i in range(len(frame_paths) - 1)
        ]
        for ax, path in zip(self.axes, frame_paths):
            show_frame(ax, path)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        for cage_id in range(len(prompts)):
            self.update(cage_id)
        self.redraw()

    def on_click(self, event) -> None:
        """Left click: inside the current cage. Right click: outside it."""
        toolbar = self.fig.canvas.toolbar
        zooming = toolbar is not None and toolbar.mode
        if event.inaxes is not self.axes[0] or event.button not in (1, 3) or zooming:
            return
        prompt = list(self.prompts.values())[self.current]
        prompt["points"].append([float(round(event.xdata)), float(round(event.ydata))])
        prompt["labels"].append(int(event.button == 1))
        self.confirm = False
        self.update(self.current)
        self.redraw()

    def on_key(self, event) -> None:
        """Handle the keys listed in the window title."""
        key = event.key or ""
        confirm, self.confirm = self.confirm, False
        if key.isdigit() and int(key) < len(self.prompts):
            self.current = int(key)
        elif key == "n":
            self.current = (self.current + 1) % len(self.prompts)
        elif key == "u":
            for values in list(self.prompts.values())[self.current].values():
                del values[-1:]
            self.update(self.current)
        elif key == "t" and self.masks:
            self.fig.suptitle("Tracking the cages onto the other videos...")
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            prompts = dict(enumerate(self.prompts.values()))
            clicked = {i: prompts[i] for i in sorted(self.masks)}
            for ax, path in zip(self.axes[1:], self.frame_paths[1:]):
                draw_masks(ax, self.track(clicked, path))
        elif key == "f":
            if self.flag_path.exists():
                self.flag_path.unlink()
            else:
                self.flag_path.touch()
        elif key == "s" and any(1 in p["labels"] for p in self.prompts.values()):
            empty = [b for b, p in self.prompts.items() if 1 not in p["labels"]]
            self.confirm = bool(empty)
            if confirm or not empty:
                self.saved = True
                plt.close(self.fig)
                return
        elif key == "q":
            plt.close(self.fig)
            return
        self.redraw()

    def update(self, cage_id: int) -> None:
        """Re-predict one cage's mask and clear the now outdated tracked masks."""
        prompt = list(self.prompts.values())[cage_id]
        self.masks.pop(cage_id, None)
        if 1 in prompt["labels"]:
            self.masks[cage_id] = self.predict(prompt)
        for ax in self.axes[1:]:
            draw_masks(ax, {})

    def redraw(self) -> None:
        """Redraw the reference masks, the current cage's points and the title."""
        draw_masks(self.axes[0], self.masks)
        prompt = list(self.prompts.values())[self.current]
        if prompt["points"]:
            colors = ["lime" if label else "red" for label in prompt["labels"]]
            xs, ys = zip(*prompt["points"])
            self.axes[0].scatter(xs, ys, c=colors, edgecolors="white", zorder=3)
        cages = "   ".join(
            f"[{i}: {bird}]" if i == self.current else f"{i}: {bird}"
            for i, bird in enumerate(self.prompts)
        )
        note = "   MOVED CAMERA" if self.flag_path.exists() else ""
        if self.confirm:
            note += "\nSome cages have no inside point: s again drops them and "
            note += "renumbers the rest"
        self.fig.suptitle(
            f"{cages}{note}\nleft click inside, right click outside | 0-9/n cage | "
            "u undo | t track onto other videos | f flag moved | s save + next | q quit"
        )
        self.fig.canvas.draw_idle()


def save_config(
    root: Path, camera_id: str, frame_path: Path, prompts: dict[str, Prompt]
) -> None:
    """Write a camera's reference frame and config, dropping cages without a mask."""
    video_id = frame_path.stem.split("_", 1)[1]
    reference = root / "frames" / camera_id / video_id / "00001.jpg"
    reference.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(frame_path, reference)
    config_path = sam2_config_path(root, camera_id)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps({b: p for b, p in prompts.items() if 1 in p["labels"]})
    )


def camera_frames(frames_path: Path) -> dict[str, list[Path]]:
    """Each camera's extracted frames, reference frame first."""
    return {
        d.name: sorted(d.glob("*.jpg"))
        for d in sorted(frames_path.iterdir())
        if d.is_dir()
    }


def click_cameras(
    frames_path: Path, root: Path, sam_model_id: str, camera: str | None = None
) -> None:
    """Click through every camera without a config, or redo just ``camera``."""
    cameras = camera_frames(frames_path)
    todo = [c for c in cameras if not sam2_config_path(root, c).exists()]
    if camera is not None:
        todo = [camera]
    for camera_id in todo:
        used = {p.name for p in (root / "frames" / camera_id).glob("*/")}
        if used - {cameras[camera_id][0].stem.split("_", 1)[1]}:
            raise ValueError(f"{root} has another reference video for {camera_id}")
    predictor = build_sam2_video_predictor_hf(sam_model_id, device="cpu")
    plt.rcParams.update({k: [] for k in plt.rcParams if k.startswith("keymap.")})
    for i, camera_id in enumerate(todo):
        print(f"{camera_id} ({len(todo) - i} left)")
        prompts: dict[str, Prompt] = {
            bird: {"points": [], "labels": []} for bird in camera_id.split(",")
        }
        if sam2_config_path(root, camera_id).exists():
            prompts |= json.loads(sam2_config_path(root, camera_id).read_text())
        frame_paths = cameras[camera_id]
        window = ClickWindow(
            frame_paths,
            prompts,
            mask_predictor(predictor, frame_paths[0]),
            partial(tracked_masks, predictor, frame_paths[0]),
            frames_path / camera_id / "moved",
        )
        plt.show()
        if not window.saved:
            break
        save_config(root, camera_id, frame_paths[0], prompts)
    left = [c for c in cameras if not sam2_config_path(root, c).exists()]
    moved = [c for c in cameras if (frames_path / c / "moved").exists()]
    print(f"Cameras left ({len(left)}): {'  '.join(left) or 'none'}")
    print(f"Flagged as moved ({len(moved)}): {'  '.join(moved) or 'none'}")


def contact_sheet(
    frames_path: Path, root: Path, sam_model_id: str, output_path: Path
) -> None:
    """Draw each saved config's masks on its reference frame, then tracked onto the rest."""
    cameras = {
        c: f
        for c, f in camera_frames(frames_path).items()
        if sam2_config_path(root, c).exists()
    }
    predictor = build_sam2_video_predictor_hf(sam_model_id, device="cpu")
    fig, axes = plt.subplots(
        len(cameras),
        3,
        figsize=(15, 3.2 * len(cameras)),
        squeeze=False,
        layout="constrained",
    )
    for row, (camera_id, frame_paths) in zip(axes, cameras.items()):
        prompts = json.loads(sam2_config_path(root, camera_id).read_text())
        reference = sam2_reference_frame(root, camera_id)
        predict = mask_predictor(predictor, reference)
        by_id = dict(enumerate(prompts.values()))
        masks = {i: predict(p) for i, p in by_id.items()}
        for ax in row:
            ax.axis("off")
        show_frame(row[0], reference)
        draw_masks(row[0], masks)
        for ax, path in zip(row[1:], frame_paths[1:]):
            show_frame(ax, path)
            draw_masks(ax, tracked_masks(predictor, reference, by_id, path))
        moved = " MOVED" if (frames_path / camera_id / "moved").exists() else ""
        cages = "  ".join(f"{i}: {bird}" for i, bird in enumerate(prompts))
        row[0].set_title(
            f"{cages}{moved}\nreference: {reference.parent.name}", fontsize=8
        )
        for i, mask in masks.items():
            if mask.any():
                y, x = (int(v.mean()) for v in np.nonzero(mask))
                row[0].text(x, y, str(i), color="white", fontsize=16, weight="bold")
    fig.savefig(output_path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    frames = commands.add_parser("frames", help="extract ~3 frames per camera")
    frames.add_argument("videos", type=Path)
    frames.add_argument("frames", type=Path)
    click = commands.add_parser("click", help="click prompts, camera by camera")
    click.add_argument("--camera", help="redo this camera, starting from its config")
    sheet = commands.add_parser("sheet", help="draw all saved masks into one image")
    for command in (click, sheet):
        command.add_argument("frames", type=Path)
        command.add_argument("root", type=Path)
        command.add_argument("--model", default="facebook/sam2.1-hiera-large")
    sheet.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "frames":
        extract_check_frames(args.videos, args.frames)
    elif args.command == "click":
        click_cameras(args.frames, args.root, args.model, args.camera)
    else:
        contact_sheet(args.frames, args.root, args.model, args.output)
