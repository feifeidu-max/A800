"""ScanNet200 frozen, label-free official-fragment extraction (Python >= 3.8).

Only the separate label readers open segment200.npy.  All public class IDs use
BASE-first order, not cfg.data.names.  Importing this module needs only NumPy;
Pointcept/Torch and the single reusable model are loaded lazily.
"""
import ast
import copy
import hashlib
import json
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


IGNORE_INDEX = -1
NUM_BASE = 12
BASE_NAMES = (
    "refrigerator", "desk", "curtain", "bookshelf", "bed", "table",
    "window", "cabinet", "door", "chair", "floor", "wall",
)
NOVEL_NAMES = (
    "trash can", "ceiling", "doorframe", "object", "shelf", "sink", "picture",
    "backpack", "couch", "box", "pillow", "radiator", "mirror", "whiteboard",
    "lamp", "toilet", "book", "monitor", "towel", "tv", "clothes", "coffee table",
    "office chair", "nightstand", "bag", "dresser", "toilet paper", "recycling bin",
    "kitchen cabinet", "bathtub", "telephone", "plant", "stool", "keyboard",
    "shoe", "jacket", "shower curtain", "armchair", "microwave", "computer tower",
    "bathroom vanity", "kitchen counter", "shower wall", "paper towel dispenser",
    "file cabinet",
)
CLASS_NAMES = BASE_NAMES + NOVEL_NAMES
# Values are segment200.npy's contiguous indices, NOT ScanNet NYU semantic IDs.
RAW_CLASS_IDS = (
    23, 8, 18, 16, 10, 3, 14, 6, 4, 1, 2, 0, 48, 35, 118, 172, 7, 12, 13, 41,
    5, 22, 11, 80, 61, 45, 24, 15, 19, 17, 26, 28, 27, 21, 9, 29, 40, 31,
    42, 81, 25, 36, 85, 34, 32, 39, 53, 103, 47, 20, 51, 54, 173, 117, 101, 71, 65,
)
QUERY_MODEL_KEYS = frozenset((
    "coord", "grid_coord", "feat", "color", "normal", "offset", "batch",
    "index", "inverse", "grid_size", "min_coord", "displacement",
))
MODEL_REQUIRED_KEYS = frozenset(("coord", "grid_coord", "feat", "offset"))


class ProtocolError(ValueError):
    """An information boundary or provenance assertion failed."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def stable_seed(seed, *parts):
    return int(sha256_json([int(seed)] + [str(p) for p in parts])[:8], 16)


def parent_scene(scene_id):
    """Group chunks by source scene; do not split a source scene across banks.

    ScanNet200 scan IDs (sceneXXXX_YY) are kept intact.  ScanNet++ is not an
    implemented extractor, but its explicit chunk suffixes are grouped here.
    """
    name = str(scene_id).replace("\\", "/").rstrip("/").split("/")[-1]
    return re.split(r"(?:__|[_-])chunk(?:[_-]?\d+)$", name, maxsplit=1)[0]


def assert_scene_disjoint(memory_scenes, dev_scenes):
    overlap = {parent_scene(s) for s in memory_scenes} & {
        parent_scene(s) for s in dev_scenes
    }
    if overlap:
        raise ProtocolError("memory/dev parent-scene overlap: %s" % sorted(overlap))


def parse_support_manifest(path, shot, regis, raw_class_ids=RAW_CLASS_IDS,
                           class_names=CLASS_NAMES, num_base=NUM_BASE):
    """Parse the existing official TXT; never generate a new registration.

    sc200_regis_<K>_<10*regis>.txt lines contain RAW class ID and train/scene.
    Every novel class must have exactly K distinct registered scenes.  A strict
    entry binds scene, class, shot, and regis, and is hashed with the source TXT.
    """
    path = Path(path)
    if int(shot) != shot or int(regis) != regis or shot < 1 or regis not in range(1, 6):
        raise ProtocolError("invalid shot/regis")
    match = re.fullmatch(r"sc200_regis_(\d+)_(\d+)\.txt", path.name)
    if not match or tuple(map(int, match.groups())) != (shot, 10 * regis):
        raise ProtocolError("support filename does not match requested shot/regis")
    if len(raw_class_ids) != len(class_names) or len(set(raw_class_ids)) != len(raw_class_ids):
        raise ProtocolError("invalid class mapping")
    raw_to_class = {int(raw): i for i, raw in enumerate(raw_class_ids)}
    by_class = {i: set() for i in range(num_base, len(class_names))}
    entries, seen_pairs = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("\t")
        if len(parts) != 2 or not re.fullmatch(r"\d+", parts[0]):
            raise ProtocolError("malformed support line %d" % lineno)
        raw_id = int(parts[0])
        class_id = raw_to_class.get(raw_id, -1)
        if class_id < num_base:
            raise ProtocolError("support line %d is not an authorized novel class" % lineno)
        if not re.fullmatch(r"train/scene\d{4}_\d{2}", parts[1]):
            raise ProtocolError("support entry must name a ScanNet200 train scene")
        scene = parts[1].split("/")[1]
        pair = (scene, class_id)
        if pair in seen_pairs:
            raise ProtocolError("duplicate registered (scene,class)")
        seen_pairs.add(pair)
        by_class[class_id].add(scene)
        entries.append(dict(
            dataset="ScanNet200", scene=scene, parent_scene=parent_scene(scene),
            chunk=None, split="train", class_id=class_id, raw_class_id=raw_id,
            class_name=class_names[class_id], shot=int(shot), regis=int(regis),
        ))
    wrong = {class_names[c]: len(scenes) for c, scenes in by_class.items()
             if len(scenes) != shot}
    if wrong:
        raise ProtocolError("support class coverage/shot mismatch: %s" % wrong)
    # The audited ScanNet200 official generator uses globally distinct scans.
    if len({entry["scene"] for entry in entries}) != len(entries):
        raise ProtocolError("ScanNet200 official registration reuses a scene")
    entries.sort(key=lambda entry: (entry["class_id"], entry["scene"]))
    result = dict(
        dataset="ScanNet200", path=str(path.resolve()), sha256=sha256_file(path),
        shot=int(shot), regis=int(regis), registration_seed=int(regis) * 10,
        entries=entries,
    )
    result["entries_sha256"] = sha256_json(entries)
    return result


def mask_raw_labels(raw_labels, allowed_class_ids, raw_class_ids=RAW_CLASS_IDS):
    """Return only permitted BASE-first labels; all other points remain -1."""
    raw = np.asarray(raw_labels).reshape(-1)
    if not np.issubdtype(raw.dtype, np.integer) or np.any((raw < -1) | (raw >= 200)):
        raise ProtocolError("segment200 must contain integer contiguous IDs [-1,199]")
    allowed = set()
    for value in allowed_class_ids:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ProtocolError("class IDs must be integers in BASE-first order")
        if not 0 <= value < len(raw_class_ids):
            raise ProtocolError("class ID out of range")
        allowed.add(int(value))
    # Build the whitelist lookup before applying it to raw GT.
    lookup = np.full(200, IGNORE_INDEX, dtype=np.int32)
    for class_id in allowed:
        lookup[raw_class_ids[class_id]] = class_id
    result = np.full(raw.size, IGNORE_INDEX, dtype=np.int32)
    valid = raw >= 0
    result[valid] = lookup[raw[valid]]
    return result


def query_model_input(fragment):
    """Fail closed: never silently forward labels or unknown metadata."""
    unexpected = set(fragment) - QUERY_MODEL_KEYS
    if unexpected:
        raise ProtocolError("forbidden query model fields: %s" % sorted(unexpected))
    missing = MODEL_REQUIRED_KEYS - set(fragment)
    if missing:
        raise ProtocolError("missing model geometry fields: %s" % sorted(missing))
    return {key: fragment[key] for key in fragment if key in QUERY_MODEL_KEYS}


def restore_raw(values, inverse=None, raw_count=None):
    """Restore the raw point axis; rejects invalid/missing inverse maps."""
    values = np.asarray(values)
    if inverse is None:
        if raw_count is not None and len(values) != raw_count:
            raise ProtocolError("point count changed without an inverse map")
        return values
    inverse = np.asarray(inverse)
    if inverse.ndim != 1 or not np.issubdtype(inverse.dtype, np.integer):
        raise ProtocolError("inverse must be a one-dimensional integer map")
    if raw_count is not None and len(inverse) != raw_count:
        raise ProtocolError("inverse length does not equal raw point count")
    if np.any((inverse < 0) | (inverse >= len(values))):
        raise ProtocolError("inverse contains an out-of-range point")
    return values[inverse]


class FragmentAccumulator:
    """Official per-fragment softmax sum plus same-pass feature average."""
    def __init__(self, num_points, num_classes, feature_dim=256):
        self.prob = np.zeros((num_points, num_classes), dtype=np.float32)
        self.feat = np.zeros((num_points, feature_dim), dtype=np.float32)
        self.count = np.zeros(num_points, dtype=np.int32)
        self.fragments = 0

    def add(self, index, prob, feat):
        index = np.asarray(index)
        prob, feat = np.asarray(prob, dtype=np.float32), np.asarray(feat, dtype=np.float32)
        if index.ndim != 1 or not np.issubdtype(index.dtype, np.integer):
            raise ProtocolError("fragment index must be an integer vector")
        if np.any((index < 0) | (index >= len(self.count))):
            raise ProtocolError("fragment index is outside the raw/voxel point axis")
        if len(np.unique(index)) != len(index):
            raise ProtocolError("official fragment must not repeat a point index")
        if prob.shape != (len(index), self.prob.shape[1]) or feat.shape != (len(index), self.feat.shape[1]):
            raise ProtocolError("logit/feature/index alignment mismatch")
        if not np.isfinite(prob).all() or not np.isfinite(feat).all():
            raise ProtocolError("non-finite model outputs")
        if np.any(prob < 0) or not np.allclose(prob.sum(1), 1, atol=1e-5):
            raise ProtocolError("fragment probabilities must be softmax outputs")
        self.prob[index] += prob
        self.feat[index] += feat
        self.count[index] += 1
        self.fragments += 1

    def finish(self, inverse=None, raw_count=None):
        if not self.fragments or np.any(self.count == 0):
            raise ProtocolError("official fragments did not cover every point")
        # Positive row scaling preserves the official sum's argmax exactly.
        self.prob /= self.prob.sum(1, keepdims=True)
        self.feat /= self.count[:, None]
        return (restore_raw(self.prob, inverse, raw_count),
                restore_raw(self.feat, inverse, raw_count))


def _find_root(config_path):
    for directory in [Path(config_path).parent] + list(Path(config_path).parents):
        if (directory / "pointcept" / "datasets" / "scannet.py").is_file():
            return directory
    raise ProtocolError("config must be inside the audited HOP3D checkout")


def _validate_test_recipe(test):
    """Accept only the audited first-version, geometry-only test pipeline.

    Intentional fail-closed limits prevent a future label-aware transform, train
    crop, or Collect(feat_keys=['segment']) from entering inference unnoticed.
    """
    if test.get("type") != "ScanNet200Dataset_TEST" or not test.get("test_mode"):
        raise ProtocolError("requires official ScanNet200Dataset_TEST test_mode=True")
    pre = test.get("transform", [])
    if pre != [dict(type="CenterShift", apply_z=True), dict(type="NormalizeColor")]:
        raise ProtocolError("unaudited pre-transform recipe")
    cfg = test["test_cfg"]
    voxel = cfg.get("voxelize", {})
    expected = dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="test",
                    keys=("coord", "color", "normal"), return_grid_coord=True)
    if dict(voxel) != expected:
        raise ProtocolError("unaudited test voxelization recipe")
    if dict(cfg.get("crop", {})) != dict(type="SphereCrop", point_max=102400, mode="all"):
        raise ProtocolError("unaudited official all-crop recipe")
    expected_post = [dict(type="CenterShift", apply_z=False), dict(type="ToTensor"),
                     dict(type="Collect", keys=("coord", "grid_coord", "index", "color"),
                          feat_keys=("color", "normal"))]
    if cfg.get("post_transform") != expected_post:
        raise ProtocolError("unaudited post-transform/feature fields")
    expected_aug = [[dict(type="RandomRotateTargetAngle", angle=[0], axis="z",
                          center=[0, 0, 0], p=1)]]
    if cfg.get("aug_transform") != expected_aug:
        raise ProtocolError("unaudited augmentation recipe")


class FrozenExtractor:
    """One model, reused across support/dev/query, without any GT in forward.

    Constructor checks metadata on CPU.  First extract_scene/sha256_model loads
    the model.  Returned coord/point_id are in the ORIGINAL .npy row order;
    feat is the unnormalized 256-D mean over the same official fragments used
    for prob.  Matching code may normalize a copy, never the classifier input.
    """
    def __init__(self, config_path, weight_path, device="cuda:0", seed=20261106):
        self.config_path = Path(config_path).resolve()
        self.root = _find_root(self.config_path)
        self.weight_path = Path(weight_path)
        if not self.weight_path.is_absolute() and not self.weight_path.is_file():
            self.weight_path = self.root / self.weight_path
        self.weight_path = self.weight_path.resolve()
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        from pointcept.utils.config import Config
        # This inference adapter needs the native RegisTrainSegmentor only;
        # importing training/teacher extensions is neither required nor allowed.
        self.cfg = Config.fromfile(str(self.config_path), import_custom_modules=False)
        self.class_names = list(CLASS_NAMES)
        self.num_base, self.num_classes = NUM_BASE, len(CLASS_NAMES)
        self.raw_class_ids = list(RAW_CLASS_IDS)
        self.device, self.seed = str(device), int(seed)
        self.model, self._torch, self._datasets = None, None, {}
        self.timings, self.checks = {}, {}
        self._check_constants()
        model_cfg = self.cfg.model
        if (model_cfg.type != "RegisTrainSegmentor" or model_cfg.num_base_classes != 12
                or model_cfg.num_novel_classes != 45 or model_cfg.backbone_out_channels != 256):
            raise ProtocolError("only the audited 12+45 RegisTrainSegmentor/256-D is supported")
        _validate_test_recipe(self.cfg.data.test)
        self.data_root = Path(self.cfg.data.test.data_root)
        if not self.data_root.is_absolute():
            self.data_root = self.root / self.data_root
        self.data_root = self.data_root.resolve()
        regis_names = list(self.cfg.regis_train_list)
        if len(regis_names) != 1 or not re.fullmatch(r"regis[1-5]", regis_names[0]):
            raise ProtocolError("config must select exactly one registration trial")
        self.regis = int(regis_names[0][-1])
        self.shot = int(self.cfg.k_shot)
        regis_cfg = self.cfg.data[regis_names[0]]
        if int(regis_cfg.seed) != self.regis * 10 or int(regis_cfg.k_shot) != self.shot:
            raise ProtocolError("config registration seed/shot mismatch")
        weight_trials = set(int(s) for s in re.findall(r"regis([1-5])(?!\d)", str(self.weight_path)))
        if weight_trials != {self.regis}:
            raise ProtocolError("checkpoint path must identify the selected registration trial")
        self.support_manifest = parse_support_manifest(
            self.data_root / ("sc200_regis_%d_%d.txt" % (self.shot, 10 * self.regis)),
            self.shot, self.regis,
        )
        self._support_classes = {}
        for entry in self.support_manifest["entries"]:
            self._support_classes.setdefault(entry["scene"], set()).add(entry["class_id"])
        self.config_sha256 = sha256_file(self.config_path)
        self.checkpoint_sha256 = sha256_file(self.weight_path)
        audited = (
            "pointcept/datasets/scannet.py", "pointcept/datasets/defaults.py",
            "pointcept/datasets/transform.py", "pointcept/datasets/utils.py",
            "pointcept/models/default.py", "pointcept/engines/test.py",
            "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py",
        )
        self.source_sha256 = {name: sha256_file(self.root / name) for name in audited}
        self.checks = dict(
            query_gt_loaded=False, gt_before_transform="constant_ignore_only",
            model_input_fields=sorted(QUERY_MODEL_KEYS), class_order="base_first",
            official_test_recipe=True, feature_dim=256, dataset="ScanNet200",
            support_train_exposure=True, support_loo_is_encoder_unseen=False,
        )

    def _check_constants(self):
        path = self.root / "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py"
        found = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in (
                            "CLASS_LABELS_BASE", "CLASS_LABELS_BASE_NOVEL", "CLASS_LABELS_200"):
                        found[target.id] = ast.literal_eval(node.value)
        base = tuple(found["CLASS_LABELS_BASE"])
        novel = tuple(n for n in found["CLASS_LABELS_BASE_NOVEL"] if n not in base)
        raw_ids = tuple(found["CLASS_LABELS_200"].index(n) for n in base + novel)
        if base + novel != CLASS_NAMES or raw_ids != RAW_CLASS_IDS:
            raise ProtocolError("official constants differ from the audited class mapping")

    def list_scenes(self, split):
        if split not in ("train", "val", "test"):
            raise ProtocolError("split must be train, val, or test")
        directory = self.data_root / split
        if not directory.is_dir():
            raise FileNotFoundError(str(directory))
        return sorted(p.name for p in directory.iterdir()
                      if p.is_dir() and re.fullmatch(r"scene\d{4}_\d{2}", p.name))

    def _scene_path(self, scene_id, split):
        if split not in ("train", "val", "test") or not re.fullmatch(r"scene\d{4}_\d{2}", str(scene_id)):
            raise ProtocolError("invalid split/scene identifier")
        path = self.data_root / split / str(scene_id)
        if not path.is_dir():
            raise FileNotFoundError(str(path))
        return path

    def _read_labels(self, scene_id, split, allowed_classes):
        path = self._scene_path(scene_id, split) / "segment200.npy"
        raw = np.load(str(path), allow_pickle=False)
        return mask_raw_labels(raw, allowed_classes, self.raw_class_ids)

    def load_eval_labels(self, scene_id, split="val"):
        """Evaluator-only full 57-class raw-row labels; never called by extraction."""
        return self._read_labels(scene_id, split, range(self.num_classes))

    def load_base_labels(self, scene_id, split="train"):
        """Development/base-bank reader: return only the 12 legal base labels."""
        if split != "train":
            raise ProtocolError("development labels are restricted to train scenes")
        return self._read_labels(scene_id, split, range(self.num_base))

    def load_authorized_support_labels(self, scene_id, allowed_class_ids, allow_base=True):
        allowed = list(allowed_class_ids)
        # Validate integer type/range even for an empty raw array.
        mask_raw_labels(np.empty(0, dtype=np.int32), allowed, self.raw_class_ids)
        novel = {int(c) for c in allowed if c >= self.num_base}
        registered = self._support_classes.get(str(scene_id), set())
        if not novel.issubset(registered):
            raise ProtocolError("novel class is not registered for this (scene,shot,regis)")
        if not allow_base and any(c < self.num_base for c in allowed):
            raise ProtocolError("base labels requested with allow_base=False")
        authorized = novel | (set(range(self.num_base)) if allow_base else set())
        return self._read_labels(scene_id, "train", authorized)

    def _dataset(self, split):
        if split in self._datasets:
            return self._datasets[split]
        from pointcept.datasets.defaults import DefaultDataset
        owner = self

        class GeometryOnlyDataset(DefaultDataset):
            # Never invoke ScanNet.get_data(), which opens complete scene GT.
            def get_data_list(self):
                return [str(owner._scene_path(scene, split)) for scene in owner.list_scenes(split)]

            def get_data(self, idx):
                path = Path(self.data_list[idx])
                data = {key: np.load(str(path / (key + ".npy")), allow_pickle=False).astype(np.float32)
                        for key in ("coord", "color", "normal")}
                n = len(data["coord"])
                if n == 0 or any(data[k].shape != (n, 3) for k in data):
                    raise ProtocolError("invalid raw geometry shape")
                if any(not np.isfinite(data[k]).all() for k in data):
                    raise ProtocolError("non-finite raw geometry")
                self.raw_coord = data["coord"].copy()
                data["name"] = path.name
                data["segment"] = np.full(n, IGNORE_INDEX, dtype=np.int32)
                return data

        cfg = copy.deepcopy(dict(self.cfg.data.test))
        cfg.pop("type")
        cfg.update(split=split, data_root=str(self.data_root), cache=False, loop=1)
        dataset = GeometryOnlyDataset(**cfg)
        dataset.scene_to_idx = {Path(p).name: i for i, p in enumerate(dataset.data_list)}
        self._datasets[split] = dataset
        return dataset

    @contextmanager
    def _rng(self, seed):
        torch = self._torch
        python_state, numpy_state = random.getstate(), np.random.get_state()
        device = torch.device(self.device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                random.seed(seed)
                np.random.seed(seed)
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _ensure_model(self):
        if self.model is not None:
            return
        import torch
        from pointcept.models import build_model
        self._torch = torch
        device = torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        started = time.perf_counter()
        with self._rng(self.seed):
            model = build_model(self.cfg.model)
            checkpoint = torch.load(str(self.weight_path), map_location="cpu")
            if "state_dict" not in checkpoint:
                raise ProtocolError("checkpoint has no state_dict")
            state = {key[7:] if key.startswith("module.") else key: value
                     for key, value in checkpoint["state_dict"].items()}
            if len(state) != len(checkpoint["state_dict"]):
                raise ProtocolError("duplicate checkpoint keys after DDP prefix removal")
            model.load_state_dict(state, strict=True)
            model.requires_grad_(False)
            model.eval()
            self.model = model.to(device)
            del checkpoint, state
        self.timings["model_load_s"] = time.perf_counter() - started

    def sha256_model(self):
        """Hash names, dtypes, shapes and bytes of every parameter AND buffer."""
        self._ensure_model()
        digest = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(sha256_json([name, str(tensor.dtype), list(tensor.shape)]).encode("ascii"))
            digest.update(tensor.reshape(-1).view(self._torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def extract_scene(self, scene_id, split="val"):
        self._scene_path(scene_id, split)
        self._ensure_model()
        torch = self._torch
        from pointcept.datasets.utils import collate_fn
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ProtocolError("model is not frozen/eval")
        started = time.perf_counter()
        scene_seed = stable_seed(self.seed, split, scene_id)
        forward_s, aggregate_s = 0.0, 0.0
        with self._rng(scene_seed):
            dataset = self._dataset(split)
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[str(scene_id)])
            raw_coord = dataset.raw_coord
            segment = np.asarray(prepared.pop("segment"))
            if np.any(segment != IGNORE_INDEX):
                raise ProtocolError("non-placeholder labels reached test transforms")
            inverse = prepared.get("inverse")
            if "origin_segment" in prepared and np.any(np.asarray(prepared["origin_segment"]) != IGNORE_INDEX):
                raise ProtocolError("non-placeholder original labels reached transforms")
            fragments = prepared.pop("fragment_list")
            accumulator = FragmentAccumulator(len(segment), self.num_classes)
            prepare_s = time.perf_counter() - started
            captured = []

            def capture(_module, _inputs, output):
                feature = output.feat if hasattr(output, "feat") else output
                if not isinstance(feature, torch.Tensor) or feature.ndim != 2 or feature.shape[1] != 256:
                    raise ProtocolError("backbone hook did not return final 256-D point features")
                captured.append(feature.detach())

            handle = self.model.backbone.register_forward_hook(capture)
            try:
                with torch.no_grad():
                    for fragment in fragments:
                        batch = query_model_input(collate_fn([fragment]))
                        index = batch["index"].cpu().numpy()
                        captured.clear()
                        t0 = time.perf_counter()
                        batch = {key: value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                                 for key, value in batch.items()}
                        logits = self.model(batch)["seg_logits"]
                        if len(captured) != 1 or captured[0].shape[0] != logits.shape[0]:
                            raise ProtocolError("features/logits did not share exactly one backbone pass")
                        prob = torch.softmax(logits, dim=-1).float().cpu().numpy()
                        feat = captured[0].float().cpu().numpy()
                        forward_s += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        accumulator.add(index, prob, feat)
                        aggregate_s += time.perf_counter() - t0
                        captured.clear()
                        del logits, feat, prob, batch
                        if self.cfg.get("empty_cache", False) and self.device.startswith("cuda"):
                            torch.cuda.empty_cache()
            finally:
                handle.remove()
            t0 = time.perf_counter()
            prob, feat = accumulator.finish(inverse, len(raw_coord))
            aggregate_s += time.perf_counter() - t0
        timings = dict(prepare_s=prepare_s, forward_s=forward_s, aggregate_s=aggregate_s,
                       total_s=time.perf_counter() - started, fragments=accumulator.fragments)
        checks = dict(self.checks, raw_points=len(raw_coord), point_id_is_raw_row=True,
                      scene_seed=scene_seed, same_forward=True, amp=False,
                      min_point_visits=int(accumulator.count.min()),
                      max_point_visits=int(accumulator.count.max()),
                      original_mapping="inverse" if inverse is not None else "identity")
        self.timings["last_scene"] = timings
        self.checks["last_scene"] = {k: checks[k] for k in (
            "raw_points", "scene_seed", "same_forward", "original_mapping")}
        return dict(coord=raw_coord, feat=feat, prob=prob,
                    point_id=np.arange(len(raw_coord), dtype=np.int64),
                    timings=timings, checks=checks)
