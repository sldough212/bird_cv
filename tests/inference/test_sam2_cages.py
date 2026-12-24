"""The ``sam2`` segmenter's vote over sampled frames, with SAM2 faked."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from bird_cv.inference import cages
from bird_cv.inference.cages import Sam2CageSegmenter

H, W = 60, 100


def _box(x0: int, x1: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=bool)
    mask[10:50, x0:x1] = True
    return mask


# Prompt-config order is right to left, so row-major renumbering would show
RIGHT, LEFT, EMPTY = _box(60, 90), _box(10, 40), np.zeros((H, W), dtype=bool)


def _segment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[tuple[np.ndarray, np.ndarray]],
) -> list[cages.Keyframe]:
    """Segment a video whose i-th sampled frame gets ``samples[i]`` from SAM2."""
    video, reference = tmp_path / "v.mp4", tmp_path / "ref.jpg"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    for _ in range(20):
        writer.write(np.zeros((H, W, 3), dtype=np.uint8))
    writer.release()
    cv2.imwrite(str(reference), np.zeros((H, W, 3), dtype=np.uint8))
    results = iter(samples)

    def fake_predict(data_path: Path, **_: object) -> dict:
        # Every sampled frame is its own 2-frame SAM2 run
        assert sorted(p.name for p in data_path.iterdir()) == ["00000.jpg", "00001.jpg"]
        masks = {i: m[None] for i, m in enumerate(next(results))}
        return {0: {i: ~m for i, m in masks.items()}, 1: masks}

    monkeypatch.setattr(cages, "set_sam_and_predict", fake_predict)
    segmenter = Sam2CageSegmenter(
        None, "", tmp_path / "c.json", reference, "cpu", sample_frames=len(samples)
    )
    keyframes = segmenter.segment_video(video, chunk_frames=5)
    assert next(results, None) is None  # every sample was used
    return keyframes


def test_vote_outvotes_a_blocked_sample_and_ignores_empty_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = [
        (_box(0, 100), EMPTY),  # person in front of one cage, the other not found
        (RIGHT, EMPTY),
        (RIGHT, LEFT),
    ]
    [(start, masks)] = _segment(tmp_path, monkeypatch, samples)
    assert start == 0 and list(masks) == ["0", "1"]
    assert np.array_equal(masks["0"], RIGHT)
    assert np.array_equal(masks["1"], LEFT)


def test_cage_empty_in_every_sample_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match=r"v\.mp4.*cage 1"):
        _segment(tmp_path, monkeypatch, [(RIGHT, EMPTY)] * 3)
