"""Stage A: presence recall vs gap fill and det_conf, from saved tracker output.

Re-runs fill_gaps offline on inference ``detections/`` and scores against
ground truth, per split and camera. Empty-cage frames aren't saved, so gap
fill may bridge them (checked against the sweep rows).
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

from bird_cv.core.schemas import KEY_COLUMNS
from bird_cv.detection.types import Detection
from bird_cv.evaluation.e2e import join_predictions, load_ground_truth
from bird_cv.evaluation.metrics import box_columns, box_iou, frame_metrics
from bird_cv.inference.gap_fill import fill_gaps

RES = Path.home() / "Documents/code/bird_cv_results"
RUN = (
    RES / "infer" / sys.argv[1]
    if len(sys.argv) > 1
    else RES / "infer/groups_rfdetr_vjepa2"
)
SPLITS = {"val": RUN / "val_sweep/gap0_conf0.05", "test": RUN / "test"}
CLASSES = ["awake", "restful", "restless", "no_bird"]
CAGE = ["camera_id", "video_id", "cage_id"]


def load(split_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Raw detections and each cage's frame count."""
    det = pl.concat(
        pl.read_parquet(p, glob=False)
        for p in sorted((split_dir / "detections").rglob("*.parquet"))
    )
    pred = pl.concat(
        pl.read_parquet(p, columns=[*KEY_COLUMNS], glob=False)
        for p in sorted((split_dir / "predictions").rglob("*.parquet"))
    )
    n = pred.group_by(CAGE).agg(n_frames=pl.col("frame").max() + 1)
    return det, n


def boxes_at(det: pl.DataFrame, n: pl.DataFrame, conf: float, gap: int) -> pl.DataFrame:
    """KEY_COLUMNS + box columns per boxed frame after fill_gaps."""
    by_cage = det.partition_by(CAGE, as_dict=True)
    rows = []
    for cam, vid, cage, n_frames in n.iter_rows():
        d = by_cage.get((cam, vid, cage))
        dets = (
            []
            if d is None
            else [
                Detection(
                    r["frame"],
                    r["track_id"],
                    r["bbox_left"],
                    r["bbox_top"],
                    r["bbox_width"],
                    r["bbox_height"],
                    r["det_conf"],
                    r["label"],
                )
                for r in d.iter_rows(named=True)
            ]
        )
        for f, b in enumerate(fill_gaps(dets, n_frames, conf, gap)):
            if b is not None:
                rows.append((cam, vid, cage, f, b.left, b.top, b.width, b.height))
    return pl.DataFrame(rows, schema=[*KEY_COLUMNS, *box_columns()], orient="row")


def score(truth: pl.DataFrame, boxes: pl.DataFrame) -> pl.DataFrame:
    """Per-frame flags: has_t, has_p, hit, iou; plus truth label and camera."""
    j = join_predictions(truth, boxes, prefix="p_")
    has_t = j["bbox_left"].is_not_null().to_numpy()
    has_p = j["p_bbox_left"].is_not_null().to_numpy()
    both = has_t & has_p
    iou = np.zeros(j.height)
    iou[both] = box_iou(
        j.select(box_columns()).to_numpy()[both].astype(float),
        j.select([f"p_{c}" for c in box_columns()]).to_numpy()[both].astype(float),
    )
    return j.select(*KEY_COLUMNS, "label").with_columns(
        has_t=pl.Series(has_t),
        has_p=pl.Series(has_p),
        iou=pl.Series(iou),
        hit=pl.Series(both & (iou >= 0.5)),
    )


def summarize(s: pl.DataFrame) -> pl.DataFrame:
    """Presence P/R, coverage, FP kinds and best-case macro-F1, per camera and pooled."""

    def one(g: pl.DataFrame) -> dict:
        t, p, h = g["has_t"], g["has_p"], g["hit"]
        tp = int(h.sum())
        mis = int((t & p & ~h).sum())
        fp = int((p & ~t).sum()) + mis
        fn = int((t & ~p).sum()) + mis
        best = g.with_columns(
            pred_label=pl.when(pl.col("has_p"))
            .then(
                pl.when(pl.col("label") == "no_bird")
                .then(pl.lit("restful"))
                .otherwise(pl.col("label"))
            )
            .otherwise(pl.lit("no_bird"))
        )
        return {
            "recall": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "coverage": float((t & p).sum() / t.sum()),
            "fp_empty": int((p & ~t).sum()),
            "fp_misloc": mis,
            "missed_nobox": int((t & ~p).sum()),
            "best_macro_f1": frame_metrics(best, CLASSES).summary()["macro_f1"],
        }

    rows = [
        {"camera_id": c} | one(g)
        for (c,), g in s.group_by("camera_id", maintain_order=True)
    ]
    return pl.DataFrame([{"camera_id": "ALL"} | one(s), *rows])


def main() -> None:
    gt = load_ground_truth(RES / "datasets/groups_prep/ground_truth.parquet")
    split = pl.read_parquet(RES / "datasets/groups_prep/split.parquet")
    out = []
    for name, d in SPLITS.items():
        det, n = load(d)
        cams = split.filter(pl.col("split") == name)["camera_id"].implode()
        truth = gt.filter(pl.col("camera_id").is_in(cams)).join(
            n.select(CAGE), on=CAGE, how="semi"
        )
        for conf in (0.25, 0.4, 0.5, 0.6, 0.75):
            for gap in (0, 4, 8, 16, 32, 64):
                t = summarize(score(truth, boxes_at(det, n, conf, gap)))
                out.append(
                    t.with_columns(
                        split=pl.lit(name), det_conf=pl.lit(conf), gap=pl.lit(gap)
                    )
                )
    res = pl.concat(out)
    res.write_parquet(Path(__file__).with_name(f"stage_a_{RUN.name}.parquet"))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print(res.filter(pl.col("camera_id") == "ALL").drop("camera_id"))


if __name__ == "__main__":
    main()
