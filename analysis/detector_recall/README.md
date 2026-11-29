# Detector recall in the bird-crop pipeline

Where RF-DETR + V-JEPA 2 (`groups_rfdetr_vjepa2`, dataset `groups_prep`, split v2) loses bird frames between the detector and the pipeline. All numbers come from saved tracker output (`infer/.../detections/`) re-run through `fill_gaps` offline; no new inference.

Reproduce: pull `detections/` and `predictions/` of `val_sweep/gap0_conf0.05` and `test`, plus `datasets/groups_prep/{ground_truth,split}.parquet`, into `~/Documents/code/bird_cv_results/`, then from this folder run `PYTHONPATH=../.. python stage_a.py` (grid) and `PYTHONPATH=../.. python stage_a2.py` (per camera and miss kinds). At det_conf 0.50, gap 0 these reproduce the cluster: val recall 0.889, test 0.673 (tp 26,064).

Terms: **recall/precision** are presence metrics, a hit at IoU ≥ 0.5 (ADR 0005). **Coverage**: share of true bird frames with any box. **Best-case macro-F1**: frame macro-F1 if the classifier were perfect on every boxed frame (no no_bird class, so a box on an empty frame is a wrong behavior).

## Findings (Stage A, 2026-11-29)

| det_conf, gap | Val recall | Val best-case | Test recall | Test coverage | Test best-case |
|---|---|---|---|---|---|
| 0.50, 0 (chosen) | 0.889 | 0.712 | 0.673 | 0.798 | 0.780 |
| ≤ 0.25, 0 | 0.925 | 0.726 | 0.736 | 0.871 | 0.832 |
| ≤ 0.25, 64 | 0.944 | 0.747 | 0.747 | 0.887 | 0.848 |
| ≤ 0.25, 128 | 0.947 | 0.747 | 0.764 | 0.904 | 0.892 |

1. **The val sweep chose det_conf at random.** Its nine settings span 0.482–0.484 val macro-F1; 0.50 won by 0.00002 and is the worst for recall.
2. **Nothing under 0.25 reaches gap fill.** The minimum confidence in tracker output is 0.25 on both splits (`track_high_thresh` / `new_track_thresh`), so any det_conf ≤ 0.25 is identical. Going lower needs boxes from before the tracker (Stage B).
3. **0.50 → 0.25 costs no precision**: test 0.843 → 0.844, boxes on empty frames 5 → 17.
4. **Longer gap fill helps**, though most test misses are long blind stretches (> 64 frames: 15% of bird frames on `I32,I18,H18,L14,I39`, 14% on `L19,L20`), not short gaps (< 1%). Gap 64–128 was never in the sweep. Best-case gains should be confirmed end to end, since a long carried box goes stale if the bird moves.
5. **Mislocalized boxes are the main false positive**: 5,239 test frames have a box at IoU < 0.5 against 17 boxes on empty frames. On `I32,I18,H18,L14,I39`, 14% of bird frames sit at IoU 0.3–0.5, which may be a box-convention mismatch; on val, 44% of restless frames are mislocalized (restful 3%), consistent with Kalman-smoothed boxes lagging a moving bird.
6. **A no_bird class: large on val, small on test, decided by a few stretches.** With a perfect no_bird class, best-case macro-F1 goes 0.726 → 0.888 on val (gap 0) but only 0.832 → 0.834 on test. Val's 660 no_bird frames are 16 short stretches (4–74 frames) in two cage videos, and the detector boxes nearly all of them at confidence 0.7–0.9; test's 850 are two stretches, mostly one 732-frame empty cage the detector already ignores. Before training a no_bird class, check by eye whether those val frames really have no bird: confident boxes on short gaps inside bird stretches look like missing Detect boxes, and a classifier trained to say no_bird there would learn to contradict correct detections.

## Next

- **Stage B** (cluster): dump RF-DETR boxes before the tracker (threshold 0.01, top 3) for val and test, re-running SAM2 (grid runs saved no cage masks).
- **Stage C** (local): no-tracker and tracker-replay sweeps on those boxes; raw vs Kalman box IoU for restless frames.
- Add det_conf 0.25 and gap 64/128 to the `[evaluate]` sweep and confirm end to end.
