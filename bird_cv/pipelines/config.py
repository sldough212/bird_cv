"""Shared config loading utilities for all pipelines."""

from dataclasses import dataclass, field, fields
from pathlib import Path
from datetime import datetime
from typing import Any
import os
import msgspec
import tomllib

from bird_cv.core.labels import Behaviors
from bird_cv.evaluation.e2e import sweep_settings
from bird_cv.inference.protocols import ClassifierInput
from bird_cv.inference.registry import segmenter_kinds, segmenter_option_keys
from bird_cv.preprocessing.relabel import RELABELERS, Relabeler, RelabelName
from bird_cv.training.registry import check_search_space, get_trainer, trainer_kinds

time = datetime.now().strftime("%Y%m%d_%H%M%S")

API_KEY_ENV_VAR = "LABEL_STUDIO_API_KEY"


@dataclass
class DetectConfig:
    """Configuration for the detection pipeline."""

    # Paths that must be filled in TOML
    path_to_yolo: Path
    path_to_yolo_config: Path
    path_to_tracker_config: Path
    # Training parameters
    epochs: int = 30
    device: int = 0
    tune: bool = False
    tune_iterations: int = 30
    run_name: str = "bird_yolo"
    # Paths auto-resolved by BirdCVConfig.__post_init__ (not in TOML). These
    # need a placeholder default, not just init=False, so msgspec.convert
    # doesn't treat them as required TOML fields.
    path_to_training_data: Path = field(init=False, default=Path())
    path_to_output: Path = field(init=False, default=Path())


@dataclass
class ClassifyConfig:
    """Configuration for the behavior classification pipeline."""

    # Paths that must be filled in TOML
    path_to_mae: Path
    # Training parameters
    num_frames: int = 16
    epochs: int = 10
    batch_size: int = 8
    lr: float = 1e-4
    device: str = "cuda"
    freeze_encoder: bool = True
    # Paths auto-resolved by BirdCVConfig.__post_init__ (not in TOML). These
    # need a placeholder default, not just init=False, so msgspec.convert
    # doesn't treat them as required TOML fields.
    path_to_training_data: Path = field(init=False, default=Path())
    path_to_output: Path = field(init=False, default=Path())


@dataclass
class PrepareConfig:
    """Configuration for snapshotting, splitting and preparing training data.

    Optional ``[prepare]`` TOML table; every field has a default so configs
    written before it existed still load.
    """

    # Fraction of cameras per split: sizes a new label scheme's first split
    # and guides appended cameras.
    split_ratio: dict[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    split_seed: int = 42
    # Relabeler run on the Classify export before ground truth
    # (bird_cv/preprocessing/relabel.py), and its fields.
    relabel: RelabelName = "identity"
    relabel_options: dict[str, Any] = field(default_factory=dict)
    # Every k-th frame for Detect videos that have no Classify labels yet.
    yolo_uniform_stride: int = 5
    # Frames between consecutive VideoMAE clip starts within a labeled stretch.
    videomae_clip_stride: int = 8
    # Frame cap the labeled media's standardized videos were made with
    # (standardize_video's max_frames); None if uncapped. Expected standardized
    # frame counts are computed from raw headers with it.
    standardized_max_frames: int | None = 900
    # Cage-detector frames per raw video (only with [models.cage_detector]).
    cage_frames_per_video: int = 3
    # The sam2 inference run (infer/{id}) whose saved masks the cage
    # detector trains on and `evaluate segments` scores against.
    cage_masks_run_id: str | None = None

    def relabeler(self) -> Relabeler:
        """The ``relabel`` relabeler, built with ``relabel_options``."""
        return RELABELERS[self.relabel](**self.relabel_options)


@dataclass
class SegmenterSpec:
    """Which cage segmenter inference uses. Optional ``[infer.segmenter]`` table.

    Attributes:
        kind: Registry key in :mod:`bird_cv.inference.registry`, e.g.
            ``"sam2"`` (prompted from ``path_to_segmentation_configs``, model
            ``sam_model_id``), ``"yolo_cages"`` (the ``[models.cage_detector]``
            model, no prompts; ADR 0007) or ``"whole_frame"`` (one cage per
            frame).
        options: Constructor arguments of that segmenter.
    """

    kind: str = "sam2"
    options: dict = field(default_factory=dict)


@dataclass
class InferConfig:
    """Configuration for end-to-end inference. Optional ``[infer]`` TOML table.

    The detector and classifier are the ``[models.detector]`` and
    ``[models.classifier]`` models (see :class:`ModelSpec`); the segmenter is
    ``[infer.segmenter]``.
    """

    chunk_frames: int = 900
    # Frames of overlap between consecutive VideoMAE chunks.
    chunk_overlap: int = 16
    # Carry the last box forward through gaps of at most this many frames.
    gap_fill_frames: int = 8
    # Detection confidence threshold for e2e output (not Label Studio pre-labels).
    det_conf: float = 0.25
    # Detect and track every Nth frame; gap fill (at least N - 1) covers the rest.
    detect_every: int = 1
    segmenter: SegmenterSpec = field(default_factory=SegmenterSpec)


@dataclass
class EvaluateConfig:
    """Configuration for evaluation. Optional ``[evaluate]`` TOML table."""

    iou_threshold: float = 0.5
    # Also report presence at this looser IoU (presence_loose_*).
    loose_iou_threshold: float = 0.25
    sweep_gap_fill_frames: list[int] = field(default_factory=lambda: [0, 8, 16])
    sweep_det_conf: list[float] = field(default_factory=lambda: [0.05, 0.25, 0.5])
    # Inputs and outputs are located by bird_cv.core.layout.Layout.


@dataclass
class ModelSpec:
    """Which model fills a pipeline role, for training and for inference.

    ``kind`` picks the registry entry in ``bird_cv.training.registry``,
    which knows how to train that model and how to load it for inference;
    nothing else in the pipelines names a model. A ``[models.detector]`` or
    ``[models.classifier]`` table overrides only the keys it sets, unless it
    changes ``kind``: then it starts from a bare spec (these field
    defaults) and must set ``pretrained``. Training data is located by
    :meth:`bird_cv.core.layout.Layout.dataset`.

    Attributes:
        kind: Registry key, e.g. ``"yolo"`` or ``"videomae"``.
        pretrained: Generic pretrained weights to start from (ADR 0004).
        epochs: Epochs per training run or tuning trial.
        tune: Tune hyperparameters on the frozen split before training
            (off unless set).
        tune_trials: Number of tuning trials.
        search_space: Parameter name to distribution spec, e.g.
            ``{type = "loguniform", lower = 1e-5, upper = 1e-3}`` or
            ``{type = "choice", values = [true, false]}`` (types:
            ``uniform``, ``loguniform``, ``randint`` with ``lower`` and
            ``upper``; ``choice`` with ``values``). Names are the trainer's
            training arguments. Empty means the trainer's own default
            space, if it has one.
        options: Training arguments for every run of this role, tuned or
            not (e.g. ``batch_size``). A classifier's ``num_frames`` is also
            the clip length prepare samples, and its ``input`` (``"bbox_crop"``,
            the default, or ``"cage"``) the media it classifies: ``"cage"``
            trains and infers on whole cage frames, squared to
            ``input_size`` px (default 224), and drops the detector role
            (ADR 0009). Bird crops are ``input_size`` px too: other than 224,
            they are recropped from the cage videos (ADR 0011).
        tune_options: Arguments for the tuner only (e.g. ``grace_period``,
            ``cpus_per_trial``).
        checkpoint: Weights inference loads when it isn't given a training
            run (``infer.py --train-run-id``); absolute.
        infer_options: Constructor arguments of the inference model (e.g.
            a tracker config, a window stride).
    """

    kind: str
    pretrained: str
    epochs: int = 10
    tune: bool = False
    tune_trials: int = 20
    search_space: dict[str, dict] = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    tune_options: dict = field(default_factory=dict)
    checkpoint: Path | None = None
    infer_options: dict = field(default_factory=dict)

    @property
    def input(self) -> ClassifierInput:
        """The media a classifier takes: ``options.input``, ``"bbox_crop"`` if unset."""
        return self.options.get("input", "bbox_crop")

    @property
    def input_size(self) -> int:
        """Side in px of bird crops or squared cage frames: ``options.input_size``, 224 if unset."""
        return self.options.get("input_size", 224)

    @property
    def dataset_name(self) -> str:
        """Directory of its training data: the kind's data format, suffixed by a
        non-default input and size."""
        name = get_trainer(self.kind).data_format
        name = name if self.input == "bbox_crop" else f"{name}_{self.input}"
        return name if self.input_size == 224 else f"{name}_{self.input_size}"


@dataclass
class TrainConfig:
    """Training-run settings (ADR 0004). Optional ``[train]`` table.

    Runs go to :meth:`bird_cv.core.layout.Layout.train_run`; the models
    trained are the :class:`ModelsConfig` roles.
    """

    device: int = 0


@dataclass
class ModelsConfig:
    """The model filling each pipeline role. Optional ``[models]`` table.

    Holds one :class:`ModelSpec` per role, as the optional tables
    ``[models.detector]`` and ``[models.classifier]``; training and
    inference both use them. ``[models.cage_detector]`` is opt-in: the role
    exists only if the table does, starting from
    :func:`optional_role_defaults`.
    """

    detector: ModelSpec = field(
        default_factory=lambda: ModelSpec(
            kind="yolo",
            pretrained="yolo11n.pt",
            epochs=60,
            # One Ultralytics training run; set tune = true for a Ray Tune search
            tune=False,
            tune_trials=30,
            # Empty: Ultralytics' default Ray Tune space.
            search_space={},
        )
    )
    classifier: ModelSpec = field(
        default_factory=lambda: ModelSpec(
            kind="videomae",
            pretrained="MCG-NJU/videomae-base",
            epochs=10,
            # One training run; set tune = true for a Ray Tune search
            tune=False,
            tune_trials=20,
            search_space={
                "lr": {"type": "loguniform", "lower": 1e-5, "upper": 1e-3},
                "freeze_encoder": {"type": "choice", "values": [True, False]},
                "weight_decay": {"type": "loguniform", "lower": 1e-4, "upper": 1e-1},
                "class_weighted_loss": {"type": "choice", "values": [True, False]},
            },
            options={"num_frames": 16, "batch_size": 8},
            tune_options={"cpus_per_trial": 8, "grace_period": 2},
        )
    )
    cage_detector: ModelSpec | None = None

    def roles(self) -> dict[str, ModelSpec]:
        """Every role in use (a :class:`ModelSpec` field), by name.

        Leaves out the detector when the classifier takes ``"cage"`` input.
        """
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if isinstance(getattr(self, f.name), ModelSpec)
            and not (f.name == "detector" and self.classifier.input == "cage")
        }


def _role_spec(where: str, kind: str, default: ModelSpec, table: dict) -> dict:
    """One kind's merged spec for a role, validated against the registry.

    ``table`` is the role table minus its kind subtables, merged with the
    ``kind`` subtable (``options``, ``tune_options`` and ``infer_options``
    key by key).
    """
    unknown = set(table) - {f.name for f in fields(ModelSpec)}
    if unknown:
        raise ValueError(f"Unknown keys in {where}: {sorted(unknown)}")
    if kind == default.kind:
        base = msgspec.to_builtins(default, enc_hook=lambda p: str(p))
    elif "pretrained" not in table:
        raise ValueError(f"{where} kind {kind!r} must set 'pretrained'")
    else:
        base = {}
    spec = base | table | {"kind": kind}
    check_search_space(spec.get("search_space", {}), where=where)
    options = spec.get("infer_options", {})
    if not isinstance(options, dict):
        raise ValueError(f"{where} infer_options must be a table")
    known = get_trainer(kind).infer_option_keys()
    if set(options) - known:
        raise ValueError(
            f"{where} infer_options has unknown keys "
            f"{sorted(set(options) - known)} for kind {kind!r}; "
            f"known: {sorted(known)}"
        )
    checkpoint = spec.get("checkpoint")
    if checkpoint is not None and not Path(checkpoint).is_absolute():
        raise ValueError(f"{where} checkpoint must be absolute: {checkpoint!r}")
    return spec


def optional_role_defaults() -> dict[str, ModelSpec]:
    """Defaults of the roles that exist only when their table is set."""
    return {
        "cage_detector": ModelSpec(
            kind="yolo_seg", pretrained="yolo11s-seg.pt", epochs=60, tune=False
        )
    }


def _convert_models_config(table: dict, dec_hook) -> ModelsConfig:
    """Build :class:`ModelsConfig`, merging role tables onto their defaults.

    A role table may hold one subtable per kind (``[models.detector.rfdetr]``);
    ``kind`` picks which one merges onto the role's keys, so swapping models
    is one word. Role-level keys other than ``infer_options`` (shared by every
    kind) are the default kind's. Every subtable is validated, active or not. A spec
    that keeps the default ``kind`` overrides only the keys it sets; one that
    changes ``kind`` starts from a bare :class:`ModelSpec`. Kinds, search
    spaces and ``infer_options`` are validated against
    :mod:`bird_cv.training.registry` (without importing Ray or any model).

    Raises:
        ValueError: On unknown keys in ``[models]`` or a role table, an
            unknown ``kind``, a new ``kind`` without ``pretrained`` or with
            role-level keys of the default kind, unknown
            ``infer_options``, a relative ``checkpoint``, or a malformed
            ``search_space`` entry.
    """
    optional = optional_role_defaults()
    defaults = ModelsConfig().roles() | {r: optional[r] for r in table if r in optional}
    unknown = set(table) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown keys in [models]: {sorted(unknown)}")
    merged = {}
    for role, default in defaults.items():
        where = f"[models.{role}]"
        role_table = table.get(role, {})
        if not isinstance(role_table, dict):
            raise ValueError(f"{where} must be a table")
        kind = role_table.get("kind", default.kind)
        if kind not in trainer_kinds():
            raise ValueError(
                f"{where} kind {kind!r} has no trainer; known: {trainer_kinds()}"
            )
        subtables = {k: v for k, v in role_table.items() if k in trainer_kinds()}
        # Role-level keys are the default kind's; only infer_options are shared
        role_keys = {
            k: v for k, v in role_table.items() if k not in subtables and k != "kind"
        }
        own = sorted(set(role_keys) - {"infer_options"})
        if kind != default.kind and own:
            raise ValueError(
                f"{where} keys {own} apply only to kind {default.kind!r};"
                f" set {kind!r}'s in [models.{role}.{kind}]"
            )
        for sub_kind in subtables.keys() | {kind}:
            sub = subtables.get(sub_kind, {})
            if not isinstance(sub, dict):
                raise ValueError(f"{where}.{sub_kind} must be a table")
            shared = (
                role_keys
                if sub_kind == default.kind
                else {k: v for k, v in role_keys.items() if k == "infer_options"}
            )
            spec_table = shared | sub
            for key in ("options", "tune_options", "infer_options"):
                if isinstance(shared.get(key), dict) and isinstance(sub.get(key), dict):
                    spec_table[key] = shared[key] | sub[key]
            spec = _role_spec(f"{where}.{sub_kind}", sub_kind, default, spec_table)
            if sub_kind == kind:
                merged[role] = spec
    models = msgspec.convert(merged, type=ModelsConfig, dec_hook=dec_hook)
    if models.classifier.input not in ("bbox_crop", "cage"):
        raise ValueError(
            f"[models.classifier] options.input must be 'bbox_crop' or 'cage',"
            f" not {models.classifier.input!r}"
        )
    for role, role_spec in models.roles().items():
        get_trainer(role_spec.kind).check_spec(role_spec, f"[models.{role}]")
    return models


def _convert_infer_config(table: dict, dec_hook) -> InferConfig:
    """Build :class:`InferConfig`, checking ``[infer.segmenter]`` keys and kind.

    Raises:
        ValueError: On unknown keys in ``[infer]``, ``[infer.segmenter]``
            or its ``options``, a non-table ``segmenter``, or a segmenter
            ``kind`` with no registry entry.
    """
    segmenter = table.get("segmenter", {})
    if not isinstance(segmenter, dict):
        raise ValueError("[infer] segmenter must be a table ([infer.segmenter])")
    for where, typ, keys in (
        ("[infer]", InferConfig, table),
        ("[infer.segmenter]", SegmenterSpec, segmenter),
    ):
        unknown = set(keys) - {f.name for f in fields(typ)}
        if unknown:
            raise ValueError(f"Unknown keys in {where}: {sorted(unknown)}")
    cfg = msgspec.convert(table, type=InferConfig, dec_hook=dec_hook)
    kind = cfg.segmenter.kind
    if kind not in segmenter_kinds():
        raise ValueError(
            f"[infer.segmenter] kind {kind!r} is not registered;"
            f" known: {segmenter_kinds()}"
        )
    known = segmenter_option_keys(kind)
    if set(cfg.segmenter.options) - known:
        raise ValueError(
            f"[infer.segmenter] options has unknown keys "
            f"{sorted(set(cfg.segmenter.options) - known)} for kind {kind!r}; "
            f"known: {sorted(known)}"
        )
    return cfg


@dataclass
class BirdCVConfig:
    # Core paths
    path_to_base_output: Path
    path_to_raw_videos: Path
    path_to_segmentation_configs: Path
    # Hugging Face Hub model id for the SAM2 checkpoint (e.g.
    # "facebook/sam2.1-hiera-large"), downloaded automatically on first use.
    sam_model_id: str
    # Label Studio
    api_key: str
    detect_project_name: str
    classify_project_name: str
    # Sub-configs (filled from TOML then resolved here)
    detect: DetectConfig
    classify: ClassifyConfig
    # Optional sub-configs for the new pipelines
    prepare: PrepareConfig = field(default_factory=PrepareConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    # Frame rate every raw video is standardized to; canonical frames index it
    standard_fps: int = 15
    # Class vocabulary of ground truth and predictions: the relabeler's classes
    behaviors: Behaviors = field(init=False)
    # Derived paths
    path_to_cage_videos: Path = field(init=False)
    path_to_bbox_videos: Path = field(init=False)
    path_to_cropped_cage_frames: Path = field(init=False)
    path_to_cropped_bbox_frames: Path = field(init=False)
    path_to_detect_annotations: Path = field(init=False)
    path_to_classify_annotations: Path = field(init=False)
    path_to_guidance: Path = field(init=False)
    path_to_guidance_within_camera: Path = field(init=False)
    path_to_segmentation_output: Path = field(init=False)

    def __post_init__(self):
        # Builds the relabeler, so bad relabel_options fail at load
        self.behaviors = self.prepare.relabeler().behaviors
        # Videos
        self.path_to_cage_videos = self.path_to_base_output / "cage_videos"
        self.path_to_bbox_videos = self.path_to_base_output / "cropped_bbox_videos"
        # Frames
        self.path_to_cropped_cage_frames = (
            self.path_to_base_output / "cropped_cage_frames"
        )
        self.path_to_cropped_bbox_frames = (
            self.path_to_base_output / "cropped_bbox_frames"
        )
        # Annotations
        self.path_to_detect_annotations = (
            self.path_to_base_output / "annotations" / f"{time}_detect_annotations.json"
        )
        self.path_to_classify_annotations = (
            self.path_to_base_output
            / "annotations"
            / f"{time}_classify_annotations.json"
        )
        # Split guidance
        self.path_to_guidance = (
            self.path_to_base_output / "split_guidance" / "mock_split_guidance.parquet"
        )
        self.path_to_guidance_within_camera = (
            self.path_to_base_output
            / "split_guidance"
            / "mock_split_guidance_within_camera.parquet"
        )
        # Segmentation
        self.path_to_segmentation_output = (
            self.path_to_base_output / "segmentations" / "segmentations.json"
        )
        # Resolve sub-config paths
        self.detect.path_to_training_data = (
            self.path_to_base_output / "detect" / "training_data"
        )
        self.detect.path_to_output = self.path_to_base_output / "detect" / "output"
        self.classify.path_to_training_data = (
            self.path_to_base_output / "classify" / "training_data"
        )
        self.classify.path_to_output = self.path_to_base_output / "classify" / "output"

    def sweep_settings(self) -> list[tuple[int, float]]:
        """The val sweep's (gap fill, det conf) settings.

        Just the ``[infer]`` values when no detector runs, since neither
        affects the predictions then.
        """
        if "detector" not in self.models.roles():
            return [(self.infer.gap_fill_frames, self.infer.det_conf)]
        ev = self.evaluate
        return sweep_settings(ev.sweep_gap_fill_frames, ev.sweep_det_conf)


def load_config(
    config_path: Path,
    config_type: type = BirdCVConfig,
    *,
    require_api_key: bool = True,
):
    """Load and decode a TOML config file into a typed config object.

    BirdCVConfig.detect and .classify are required nested dataclasses
    (DetectConfig / ClassifyConfig) built from the [detect] / [classify]
    TOML tables. Since those dataclasses have no valid zero-arg
    constructor, they're decoded separately here and passed in
    explicitly rather than relying on a default_factory.

    Args:
        config_path: Path to the TOML file.
        config_type: The top-level config class to build (BirdCVConfig).
        require_api_key: If False (pipelines that never talk to Label
            Studio, e.g. inference), a missing API key is allowed and left
            empty instead of raising.

    Returns:
        A fully constructed config_type instance.
    """
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    detect_data = raw.pop("detect")
    classify_data = raw.pop("classify")

    def str_to_path(typ, obj):
        if typ is Path and isinstance(obj, str):
            return Path(obj)
        return obj

    detect_cfg = msgspec.convert(detect_data, type=DetectConfig, dec_hook=str_to_path)
    classify_cfg = msgspec.convert(
        classify_data, type=ClassifyConfig, dec_hook=str_to_path
    )
    # Optional tables for the new pipelines; absent means all defaults.
    # Unknown keys raise, so a typo can't silently fall back to a default.
    optional_cfgs = {}
    for name, typ in (
        ("prepare", PrepareConfig),
        ("evaluate", EvaluateConfig),
        ("train", TrainConfig),
    ):
        table = raw.pop(name, {})
        unknown = set(table) - {f.name for f in fields(typ)}
        if unknown:
            raise ValueError(f"Unknown keys in [{name}]: {sorted(unknown)}")
        optional_cfgs[name] = msgspec.convert(table, type=typ, dec_hook=str_to_path)
    # [infer] and [models] nest tables (same unknown-key check).
    optional_cfgs["infer"] = _convert_infer_config(
        raw.pop("infer", {}), dec_hook=str_to_path
    )
    optional_cfgs["models"] = _convert_models_config(
        raw.pop("models", {}), dec_hook=str_to_path
    )

    # The Label Studio key comes from the environment when set, so it never
    # has to live in a committed TOML; a TOML value still works as a fallback.
    env_api_key = os.environ.get(API_KEY_ENV_VAR)
    if env_api_key:
        raw["api_key"] = env_api_key
    elif not raw.get("api_key") and not require_api_key:
        raw["api_key"] = ""
    elif not raw.get("api_key"):
        raise ValueError(
            f"No Label Studio API key: set {API_KEY_ENV_VAR} or api_key in {config_path}"
        )

    top_level_types = {f.name: f.type for f in fields(config_type)}
    raw = {
        key: str_to_path(top_level_types.get(key), value) for key, value in raw.items()
    }

    return config_type(**raw, detect=detect_cfg, classify=classify_cfg, **optional_cfgs)
