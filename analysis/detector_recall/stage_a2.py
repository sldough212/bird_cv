"""Stage A2: where presence misses come from, per split, camera and true class."""

import polars as pl

from stage_a import CAGE, RES, SPLITS, boxes_at, load, score, summarize
from bird_cv.evaluation.e2e import load_ground_truth

RUN_BINS = [0, 4, 16, 64, 256]


def anatomy(s: pl.DataFrame) -> pl.DataFrame:
    """Label each true bird frame: hit, mislocalized (IoU<0.5, binned) or no box (run length)."""
    s = s.filter(pl.col("has_t")).sort(*CAGE, "frame")
    # Runs of consecutive no-box bird frames within a cage
    nobox = ~pl.col("has_p")
    run_id = (nobox != nobox.shift(1).over(CAGE)).fill_null(True).cum_sum().over(CAGE)
    s = s.with_columns(run=run_id).with_columns(run_len=pl.len().over(*CAGE, "run"))
    bins = pl.col("run_len").cut(
        RUN_BINS, labels=["", "1-4", "5-16", "17-64", "65-256", ">256"]
    )
    return s.with_columns(
        kind=pl.when(pl.col("hit"))
        .then(pl.lit("hit"))
        .when(pl.col("has_p"))
        .then(
            pl.format(
                "misloc iou {}",
                pl.col("iou").cut([0.1, 0.3], labels=["<.1", ".1-.3", ".3-.5"]),
            )
        )
        .otherwise(pl.format("nobox run {}", bins.cast(pl.String)))
    )


def main() -> None:
    gt = load_ground_truth(RES / "datasets/groups_prep/ground_truth.parquet")
    split = pl.read_parquet(RES / "datasets/groups_prep/split.parquet")
    cfg = pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=3)
    cfg.__enter__()
    for name, d in SPLITS.items():
        det, n = load(d)
        cams = split.filter(pl.col("split") == name)["camera_id"].implode()
        truth = gt.filter(pl.col("camera_id").is_in(cams)).join(
            n.select(CAGE), on=CAGE, how="semi"
        )
        print(
            f"\n===== {name}: {truth['camera_id'].n_unique()} cameras, {n.height} cage videos"
        )
        for conf in (0.25, 0.5):
            s = score(truth, boxes_at(det, n, conf, 0))
            print(f"-- det_conf {conf}, gap 0, per camera")
            print(summarize(s))
            a = anatomy(s)
            print("-- true bird frames by kind (share of each camera's bird frames)")
            print(
                a.group_by("camera_id", "kind")
                .len()
                .with_columns(
                    share=pl.col("len") / pl.col("len").sum().over("camera_id")
                )
                .pivot("camera_id", index="kind", values="share")
                .sort("kind")
            )
            print("-- recall-loss by true class (share of class frames)")
            print(
                a.filter(pl.col("label").is_not_null())
                .group_by("label")
                .agg(
                    n=pl.len(),
                    hit=pl.col("hit").mean(),
                    misloc=(pl.col("has_p") & ~pl.col("hit")).mean(),
                    nobox=(~pl.col("has_p")).mean(),
                )
                .sort("label")
            )


if __name__ == "__main__":
    main()
