"""ScanNet++ frozen student inference with explicitly authorized support labels.

The tested model implementation is inherited from the SHA-bound parent module.
Only an explicit support-label request opens segment.npy.
"""
import ast
import copy
import hashlib
from pathlib import Path
import re
import sys
import types

import numpy as np


_PARENT_SHA256 = "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360"
_PARENT_PATH = Path(__file__).resolve().parent.parent / "joint_inference" / "feature_io.py"
_parent_bytes = _PARENT_PATH.read_bytes()
if hashlib.sha256(_parent_bytes).hexdigest() != _PARENT_SHA256:
    raise RuntimeError("joint_inference/feature_io.py SHA-256 mismatch")
_parent = types.ModuleType("_scannetpp_audited_parent_feature_io")
_parent.__file__ = str(_PARENT_PATH)
exec(compile(_parent_bytes, str(_PARENT_PATH), "exec"), _parent.__dict__)

ProtocolError = _parent.ProtocolError
IGNORE_INDEX = _parent.IGNORE_INDEX
QUERY_MODEL_KEYS = _parent.QUERY_MODEL_KEYS
MODEL_REQUIRED_KEYS = _parent.MODEL_REQUIRED_KEYS
sha256_file = _parent.sha256_file
sha256_json = _parent.sha256_json
stable_seed = _parent.stable_seed
query_model_input = _parent.query_model_input
restore_raw = _parent.restore_raw
FragmentAccumulator = _parent.FragmentAccumulator

NUM_BASE = 12
NUM_NOVEL = 18
NUM_CLASSES = NUM_BASE + NUM_NOVEL
NUM_RAW_CLASSES = 100
TRAIN_SPLIT = "train_grid1mm_chunk6x6_stride3x3"
BASE_NAMES = (
    "wall", "floor", "door", "ceiling", "table", "window", "box",
    "ceiling lamp", "light switch", "cabinet", "chair", "heater",
)
NOVEL_NAMES = (
    "monitor", "whiteboard", "office chair", "bottle", "doorframe", "keyboard",
    "window frame", "mouse", "paper", "blinds", "trash can", "telephone",
    "book", "shelf", "sink", "windowsill", "bag", "smoke detector",
)
CLASS_NAMES = BASE_NAMES + NOVEL_NAMES
RAW_CLASS_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21,
                 17, 13, 11, 56, 19, 45, 16, 81, 48, 7, 27, 61, 28, 18, 37, 24, 38, 76)
SOURCE_SHA256 = {
    "pointcept/datasets/defaults.py": "8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3",
    "pointcept/datasets/transform.py": "96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7",
    "pointcept/datasets/utils.py": "5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e",
    "pointcept/models/default.py": "1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b",
    "pointcept/engines/test.py": "7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084",
    "pointcept/datasets/scannet.py": "22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934",
    "pointcept/datasets/scannetpp.py": "ae112c661305ba2e36b4ce025b4b6d74f36f2c2dcb79d198308981d797191639",
    "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py": "868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362",
    "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py": "44a93927c9c9478ec01b430821581af350feb57ab6c8dd7a72f1b2d2b2a257ab",
}
_SCENE = re.compile(r"[0-9a-fA-F]{10}")
_CHUNK = re.compile(r"[0-9a-fA-F]{10}_[0-9]+")


def parent_scene(scene_id):
    """Return a valid ten-hex parent ID for a scene or registered chunk."""
    name = str(scene_id).replace("\\", "/").rstrip("/").split("/")[-1]
    if _SCENE.fullmatch(name):
        return name.lower()
    if _CHUNK.fullmatch(name):
        return name.rsplit("_", 1)[0].lower()
    raise ProtocolError("invalid ScanNet++ scene or chunk identifier")


def assert_scene_disjoint(memory_scenes, dev_scenes):
    overlap = {parent_scene(s) for s in memory_scenes} & {
        parent_scene(s) for s in dev_scenes
    }
    if overlap:
        raise ProtocolError("memory/dev parent-scene overlap: %s" % sorted(overlap))


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def mask_raw_labels(raw, allowed, class_raw_ids):
    """Map authorized raw top-100 indices to 30-class base-first indices.

    The caller supplies the audited fixed taxonomy in base-first order. A
    two-dimensional segment array uses column zero; labels not authorized are
    returned as -1. This pure function never opens a dataset or a label file.
    """
    ids = tuple(class_raw_ids)
    if (len(ids) != NUM_CLASSES or any(not _integer(v) for v in ids)
            or any(not 0 <= v < NUM_RAW_CLASSES for v in ids)
            or len(set(ids)) != NUM_CLASSES):
        raise ProtocolError("class_raw_ids must contain 30 distinct top-100 indices")
    allowed_ids = tuple(allowed)
    if any(not _integer(v) or not 0 <= v < NUM_CLASSES for v in allowed_ids):
        raise ProtocolError("allowed class IDs must be integers in [0, 29]")
    labels = np.asarray(raw)
    if labels.ndim == 2 and labels.shape[1] > 0:
        labels = labels[:, 0]
    elif labels.ndim != 1:
        raise ProtocolError("segment must have shape [N] or [N, M] with M > 0")
    if (not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < -1) or np.any(labels >= NUM_RAW_CLASSES)):
        raise ProtocolError("segment IDs must be integers in [-1, 99]")
    lookup = np.full(NUM_RAW_CLASSES, IGNORE_INDEX, dtype=np.int32)
    for class_id in allowed_ids:
        lookup[ids[class_id]] = class_id
    result = np.full(labels.shape, IGNORE_INDEX, dtype=np.int32)
    valid = labels >= 0
    result[valid] = lookup[labels[valid]]
    return result


def parse_support_manifest(path, shot, regis, raw_class_ids=RAW_CLASS_IDS,
                           class_names=CLASS_NAMES, num_base=NUM_BASE):
    """Read the official registration without generating or opening scene labels."""
    path = Path(path)
    if (not _integer(shot) or shot not in (1, 5) or not _integer(regis)
            or regis not in range(1, 6)):
        raise ProtocolError("invalid shot/regis")
    if path.name != "scpp_regis_%d_%d.txt" % (shot, regis * 10):
        raise ProtocolError("support filename does not match shot/regis")
    if (tuple(raw_class_ids) != RAW_CLASS_IDS or tuple(class_names) != CLASS_NAMES
            or num_base != NUM_BASE):
        raise ProtocolError("support taxonomy does not match audited mapping")
    raw_to_class = {raw: i for i, raw in enumerate(raw_class_ids)}
    by_class = {i: set() for i in range(NUM_BASE, NUM_CLASSES)}
    entries, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("\t")
        if len(parts) != 2 or not re.fullmatch(r"[0-9]+", parts[0]):
            raise ProtocolError("malformed support line %d" % lineno)
        raw_id = int(parts[0])
        class_id = raw_to_class.get(raw_id, -1)
        if class_id < NUM_BASE:
            raise ProtocolError("support line %d is not an authorized novel class" % lineno)
        prefix = TRAIN_SPLIT + "/"
        if not parts[1].startswith(prefix) or not _CHUNK.fullmatch(parts[1][len(prefix):]):
            raise ProtocolError("invalid registered training chunk on line %d" % lineno)
        scene = parts[1][len(prefix):]
        pair = (scene, class_id)
        if pair in seen:
            raise ProtocolError("duplicate registered (chunk,class)")
        seen.add(pair)
        by_class[class_id].add(scene)
        entries.append(dict(dataset="ScanNetpp", scene=scene, chunk=scene,
                            parent_scene=parent_scene(scene), split="train",
                            class_id=class_id, raw_class_id=raw_id,
                            class_name=class_names[class_id], shot=int(shot), regis=int(regis)))
    wrong = {class_names[c]: len(scenes) for c, scenes in by_class.items()
             if len(scenes) != shot}
    if wrong:
        raise ProtocolError("support class coverage/shot mismatch: %s" % wrong)
    entries.sort(key=lambda entry: (entry["class_id"], entry["scene"]))
    result = dict(dataset="ScanNetpp", path=str(path.resolve()), sha256=sha256_file(path),
                  shot=int(shot), regis=int(regis), registration_seed=regis * 10,
                  entries=entries)
    result["entries_sha256"] = sha256_json(entries)
    return result


def _validate_test_recipe(test):
    """Accept only the audited saved test recipe and no extra dataset keys."""
    allowed = {"type", "split", "data_root", "transform", "test_mode", "test_cfg"}
    if set(test) != allowed or test["type"] != "ScanNetPPDataset_TEST" or test["split"] != "val" or test["test_mode"] is not True:
        raise ProtocolError("unaudited ScanNet++ test dataset")
    pre = [dict(type="CenterShift", apply_z=True), dict(type="NormalizeColor"),
           dict(type="Copy", keys_dict=dict(segment="origin_segment")),
           dict(type="GridSample", grid_size=0.01, hash_type="fnv", mode="train",
                keys=("coord", "color", "normal", "segment"), return_inverse=True)]
    expected = dict(
        voxelize=dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="test",
                      keys=("coord", "color", "normal"), return_grid_coord=True),
        crop=dict(type="SphereCrop", point_max=102400, mode="all"),
        post_transform=[dict(type="CenterShift", apply_z=False), dict(type="ToTensor"),
                        dict(type="Collect", keys=("coord", "grid_coord", "index", "color"),
                             feat_keys=("color", "normal"))],
        aug_transform=[[dict(type="RandomRotateTargetAngle", angle=[0], axis="z",
                             center=[0, 0, 0], p=1)]],
    )
    if test["transform"] != pre or test["test_cfg"] != expected:
        raise ProtocolError("unaudited ScanNet++ test transform recipe")


def _find_root(config_path):
    for root in Path(config_path).resolve().parents:
        if (root / "pointcept/datasets/scannetpp.py").is_file():
            return root
    raise ProtocolError("config must be inside the audited Pointcept checkout")


def _check_constants(path):
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                        "CLASS_LABELS_100", "CLASS_LABELS_BASE", "CLASS_LABELS_BASE_NOVEL"):
                    if target.id in found:
                        raise ProtocolError("duplicate taxonomy definition")
                    found[target.id] = ast.literal_eval(node.value)
    try:
        names = tuple(found["CLASS_LABELS_BASE_NOVEL"])
        base = tuple(found["CLASS_LABELS_BASE"])
        top100 = tuple(found["CLASS_LABELS_100"])
        raw_ids = tuple(top100.index(name) for name in names)
    except (KeyError, ValueError) as exc:
        raise ProtocolError("invalid taxonomy") from exc
    if (len(top100) != NUM_RAW_CLASSES or len(set(top100)) != NUM_RAW_CLASSES
            or base != BASE_NAMES or names != CLASS_NAMES or raw_ids != RAW_CLASS_IDS):
        raise ProtocolError("source taxonomy differs from audited mapping")


class FrozenExtractor(_parent.FrozenExtractor):
    """Frozen native 12+18 student, with geometry-only scene access."""

    def __init__(self, config_path, weight_path, device="cuda:0", seed=20261106,
                 expected_metadata=None):
        self.config_path = Path(config_path).resolve()
        self.root = _find_root(self.config_path)
        self.source_sha256 = {name: sha256_file(self.root / name) for name in SOURCE_SHA256}
        if self.source_sha256 != SOURCE_SHA256:
            raise ProtocolError("audited source SHA-256 mismatch")
        _check_constants(self.root / "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py")
        for name in ("pointcept/datasets/transform.py", "pointcept/datasets/utils.py",
                     "pointcept/engines/test.py"):
            self.source_sha256[name] = sha256_file(self.root / name)
        self.weight_path = Path(weight_path)
        if not self.weight_path.is_absolute() and not self.weight_path.is_file():
            self.weight_path = self.root / self.weight_path
        self.weight_path = self.weight_path.resolve()
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        from pointcept.utils.config import Config
        self.cfg = Config.fromfile(str(self.config_path), import_custom_modules=False)
        self.class_names, self.raw_class_ids = list(CLASS_NAMES), list(RAW_CLASS_IDS)
        self.num_base, self.num_classes = NUM_BASE, NUM_CLASSES
        self.device, self.seed = str(device), int(seed)
        self.model, self._torch, self._datasets = None, None, {}
        self.timings, self.checks = {}, {}
        model = self.cfg.model
        if (model.type != "RegisTrainSegmentor" or model.num_base_classes != NUM_BASE
                or model.num_novel_classes != NUM_NOVEL or model.backbone_out_channels != 256):
            raise ProtocolError("requires native 12+18 RegisTrainSegmentor with 256-D features")
        if (list(self.cfg.data.names) != self.class_names or self.cfg.data.num_bases != NUM_BASE
                or self.cfg.data.num_base_novels != NUM_CLASSES or self.cfg.data.ignore_index != IGNORE_INDEX):
            raise ProtocolError("config class mapping mismatch")
        _validate_test_recipe(self.cfg.data.test)
        self.data_root = Path(self.cfg.data.test.data_root)
        if not self.data_root.is_absolute():
            self.data_root = self.root / self.data_root
        self.data_root = self.data_root.resolve()
        regis_names = list(self.cfg.regis_train_list)
        if len(regis_names) != 1 or not re.fullmatch(r"regis[1-5]", regis_names[0]):
            raise ProtocolError("config must select exactly one registration trial")
        self.regis = int(regis_names[0][-1])
        self.shot = self.cfg.k_shot
        regis_cfg = self.cfg.data[regis_names[0]]
        if (not _integer(self.shot) or self.shot not in (1, 5)
                or regis_cfg.type != "ScanNetPPDataset_REGIS"
                or regis_cfg.seed != 10 * self.regis or regis_cfg.k_shot != self.shot
                or regis_cfg.split != TRAIN_SPLIT):
            raise ProtocolError("config registration seed/shot/split mismatch")
        regis_root = Path(regis_cfg.data_root)
        if not regis_root.is_absolute():
            regis_root = self.root / regis_root
        if regis_root.resolve() != self.data_root:
            raise ProtocolError("test and registration roots differ")
        self.support_manifest = parse_support_manifest(
            self.data_root / ("scpp_regis_%d_%d.txt" % (self.shot, self.regis * 10)),
            self.shot, self.regis)
        self._support_classes = {}
        for entry in self.support_manifest["entries"]:
            self._support_classes.setdefault(entry["scene"], set()).add(entry["class_id"])
        self.config_sha256 = sha256_file(self.config_path)
        self.checkpoint_sha256 = sha256_file(self.weight_path)
        actual = dict(regis=self.regis, shot=self.shot, config_sha256=self.config_sha256,
                      checkpoint_sha256=self.checkpoint_sha256,
                      support_sha256=self.support_manifest["sha256"])
        if expected_metadata is not None:
            for key, value in expected_metadata.items():
                if key not in actual or actual[key] != value:
                    raise ProtocolError("expected metadata mismatch: %s" % key)
        self.checks = dict(query_gt_loaded=False, gt_before_transform="constant_ignore_only",
                           model_input_fields=sorted(QUERY_MODEL_KEYS), class_order="base_first",
                           official_test_recipe=True, feature_dim=256, dataset="ScanNetpp",
                           support_train_exposure=True, support_loo_is_encoder_unseen=False)

    def list_scenes(self, split):
        directory = self._split_dir(split)
        if not directory.is_dir():
            raise FileNotFoundError(str(directory))
        pattern = _CHUNK if split == "train" else _SCENE
        return sorted(p.name for p in directory.iterdir() if p.is_dir() and pattern.fullmatch(p.name))

    def _split_dir(self, split):
        if split == "train":
            return self.data_root / TRAIN_SPLIT
        if split == "val":
            return self.data_root / "val"
        raise ProtocolError("split must be train or val")

    def _scene_path(self, scene_id, split):
        directory = self._split_dir(split)
        pattern = _CHUNK if split == "train" else _SCENE
        if not pattern.fullmatch(str(scene_id)):
            raise ProtocolError("invalid ScanNet++ scene/chunk for split")
        path = directory / str(scene_id)
        if not path.is_dir():
            raise FileNotFoundError(str(path))
        return path

    def _read_labels(self, scene_id, split, allowed_classes):
        if split != "train":
            raise ProtocolError("support labels require a training chunk")
        raw = np.load(str(self._scene_path(scene_id, split) / "segment.npy"), allow_pickle=False)
        return mask_raw_labels(raw, allowed_classes, self.raw_class_ids)

    def load_eval_labels(self, scene_id, split="val"):
        raise ProtocolError("query ground truth is not available in this adapter")

    def load_base_labels(self, scene_id, split="train"):
        """Read only base labels from a training chunk."""
        if split != "train":
            raise ProtocolError("base labels are restricted to training chunks")
        return self._read_labels(scene_id, split, range(self.num_base))

    def load_authorized_support_labels(self, scene_id, allowed_class_ids, allow_base=True):
        allowed = list(allowed_class_ids)
        mask_raw_labels(np.empty(0, dtype=np.int32), allowed, self.raw_class_ids)
        novel = {int(c) for c in allowed if c >= self.num_base}
        registered = self._support_classes.get(str(scene_id), set())
        if not novel.issubset(registered):
            raise ProtocolError("novel class is not registered for this chunk/shot/regis")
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
            def get_data_list(self):
                return [str(owner._scene_path(scene, split)) for scene in owner.list_scenes(split)]

            def get_data(self, idx):
                path = Path(self.data_list[idx])
                data = {key: np.load(str(path / (key + ".npy")), allow_pickle=False).astype(np.float32)
                        for key in ("coord", "color", "normal")}
                n = len(data["coord"])
                if n == 0 or any(data[key].shape != (n, 3) for key in data):
                    raise ProtocolError("invalid raw geometry shape")
                if any(not np.isfinite(data[key]).all() for key in data):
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
