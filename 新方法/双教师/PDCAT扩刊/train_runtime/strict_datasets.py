"""Budget-bound Pointcept training data, independent of inference datasets.

Import as pointcept.datasets.strict_datasets before building the datasets.
The datasets accept adapter_root (or Pointcept's data_root), dataset
(sc200/scpp), registration, split, transform and loop. No raw semantic or
instance assets are opened. File digests are SHA-256 of the entire file,
including NPY headers. Verified files must remain immutable for worker lifetime.

Optional holdout_manifest binds both shots to the same support-disjoint scene
split, and filters the train dataset and its source table. The independent
PDCATTrainingHoldoutDataset uses only whole-scene geometry and projected base
labels from this split, without support, anchors, or instance evidence.
The holdout_split module must be importable from the training runtime.

Optional anchor_bank is a directory inside adapter_root containing manifest.json
with schema=pdcat_budget_anchor_bank_v1, complete=true, adapter_sha256, dataset,
registration, shot, fold, support_sha256, and records keyed by base relative_path.
Each record contains path (relative to the bank), sha256, n_points,
coord_sha256 and base_sha256. Each NPZ contains one-dimensional segment and
confidence arrays.

Optional instance_evidence_dir contains manifest.json with
schema=pdcat_instance_evidence_v1, complete=true, the same
adapter/registration identity fields, classes (exactly the adapter's base-first
names), and records keyed by relative_path. Each
record contains path, sha256, n_points, coord_sha256 and valid_count; the NPZ
contains instance_label (int16 base-first), instance_conf (float32) and
instance_valid (bool), all one-dimensional and in original point order. It
must cover selected base scenes and all records in this registration. Each
file is verified on first use; require_bank also requires a nonempty evidence
manifest. Identity binding is not a cryptographic signature.

source_table maps source IDs to paths, point counts and point_offset. Base paths
are sorted, followed by registry records in exported order. ext_point_id is the
original zero-based point index; point_offset + ext_point_id is unique within
this dataset/registration. A support_plan is an immutable epoch snapshot. Rebuild
workers/datasets for another epoch; without a plan ext_epoch defaults to -1.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
import random

import numpy as np

from holdout_split import load_holdout_manifest

from .builder import DATASETS
from .defaults import DefaultDataset


_EXT = ("ext_point_id", "ext_source_id", "ext_source_kind", "ext_epoch",
        "ext_instance_label", "ext_instance_conf", "ext_instance_valid")
_AUX = ("anchor_conf", "anchor_mask")
_GEOMETRY = {"coord": "coord.npy", "color": "color.npy", "normal": "normal.npy"}
_SAMPLERS = {"RandomDropout", "GridSample", "SphereCrop"}
_PRESERVING = {
    "CenterShift", "PositiveShift", "NormalizeCoord", "NormalizeColor",
    "RandomShift", "PointClip", "RandomRotate", "RandomScale", "RandomFlip",
    "RandomJitter", "ElasticDistortion", "ChromaticAutoContrast",
    "ChromaticTranslation", "ChromaticJitter", "ToTensor",
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, field, minimum=0):
    _need(isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
          "%s must be an integer >= %d" % (field, minimum))
    return value


def _digest(value, field):
    _need(isinstance(value, str) and len(value) == 64 and
          all(c in "0123456789abcdef" for c in value),
          "%s must be a lowercase SHA-256" % field)
    return value


def _relative(value, field):
    _need(isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
          "%s must be a nonempty '/'-separated relative path" % field)
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    _need(not posix.is_absolute() and not windows.is_absolute() and not windows.drive and
          all(part not in ("", ".", "..") for part in value.split("/")),
          "%s escapes its root or is noncanonical" % field)
    return posix.as_posix()


def _inside(root, value, field):
    rel = _relative(value, field)
    target = (root / rel).resolve()
    _need(target != root and root in target.parents, "%s escapes its root" % field)
    return target


def _inside_arg(root, value, field):
    path = Path(value)
    _need(".." not in path.parts, "%s contains path traversal" % field)
    if path.is_absolute():
        path = path.resolve()
        _need(path != root and root in path.parents, "%s escapes adapter_root" % field)
        return path
    return _inside(root, str(value), field)


def _under_prefix(path, prefix):
    return path == prefix or path.startswith(prefix + "/")


def _read_json(path):
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    _need(isinstance(result, dict), "%s must contain a JSON object" % path)
    return result


def _adapter_json(path):
    with path.open("rb") as stream:
        raw = stream.read()
    result = json.loads(raw.decode("utf-8"))
    _need(isinstance(result, dict), "%s must contain a JSON object" % path)
    return result, hashlib.sha256(raw).hexdigest()


class _StrictDataset(DefaultDataset):
    _point_fields = _EXT + _AUX

    def __init__(self, adapter_root=None, data_root=None, dataset=None,
                 registration=None, split=None, k_shot=None, seed=None, fold=None,
                 transform=None, test_mode=False, test_cfg=None, cache=False,
                 ignore_index=-1, loop=1, epoch=None, holdout_manifest=None):
        _need(adapter_root is not None or data_root is not None, "adapter_root is required")
        if adapter_root is not None and data_root is not None:
            _need(Path(adapter_root).resolve() == Path(data_root).resolve(),
                  "adapter_root and data_root disagree")
        _need(not test_mode and test_cfg is None, "strict datasets are training-only")
        _need(not cache, "Pointcept shared cache is not budget-aware")
        _need(ignore_index == -1, "strict unknown label must be -1")
        _integer(loop, "loop", 1)
        _need(dataset in ("sc200", "scpp"), "dataset must be sc200 or scpp")
        _need(isinstance(registration, str) and registration, "registration is required")
        self.adapter_root = Path(adapter_root or data_root).resolve()
        self.dataset = dataset
        self.registration_name = registration
        self._verified = {}
        adapter_path = _inside(self.adapter_root, "adapter.json", "adapter.json")
        adapter, self.adapter_sha256 = _adapter_json(adapter_path)
        _need(adapter.get("schema") == "pdcat_budget_adapter_v1", "invalid adapter schema")
        _need(isinstance(adapter.get("datasets"), dict) and dataset in adapter["datasets"],
              "dataset absent from adapter")
        spec = adapter["datasets"][dataset]
        _need(isinstance(spec, dict), "invalid dataset manifest")
        geometry_root = Path(spec["original_geometry_root"])
        _need(geometry_root.is_absolute(), "original_geometry_root must be absolute")
        self.geometry_root = geometry_root.resolve()
        _need(self.geometry_root.is_dir(), "original_geometry_root must be an existing directory")
        _need(self.geometry_root != self.adapter_root and
              self.geometry_root not in self.adapter_root.parents and
              self.adapter_root not in self.geometry_root.parents,
              "adapter and geometry roots must be disjoint")
        self.base_class_names = self._names(spec.get("base_names"), "base_names")
        self.novel_class_names = self._names(spec.get("novel_names"), "novel_names")
        _need(len(self.base_class_names) == 12, "expected exactly 12 base classes")
        classes = self.base_class_names + self.novel_class_names
        _need(spec.get("classes") == classes and len(set(classes)) == len(classes),
              "classes must be unique and base-first")
        self.classes = classes
        raw_map = spec.get("raw_id_to_basefirst")
        _need(isinstance(raw_map, dict) and raw_map, "missing raw_id_to_basefirst")
        self.raw_map = {}
        for key, value in raw_map.items():
            _need(isinstance(key, str) and key.isdigit() and str(int(key)) == key,
                  "raw ID keys must be canonical decimal strings")
            _integer(value, "basefirst ID", -1)
            _need(value < len(classes), "basefirst ID out of bounds")
            self.raw_map[key] = value
        filenames = spec.get("geometry_filenames")
        if isinstance(filenames, list):
            _need(len(filenames) == 3 and set(filenames) == set(_GEOMETRY.values()),
                  "geometry_filenames must contain only coord/color/normal NPY files")
        else:
            _need(filenames == _GEOMETRY,
                  "geometry_filenames must map coord/color/normal to their NPY files")
        prefixes = spec.get("allowed_train_prefixes")
        _need(isinstance(prefixes, list) and prefixes, "missing allowed_train_prefixes")
        self.allowed_train_prefixes = tuple(_relative(x, "allowed prefix") for x in prefixes)
        if split is None:
            _need(len(self.allowed_train_prefixes) == 1,
                  "split is required with multiple allowed prefixes")
            split = self.allowed_train_prefixes[0]
        split = _relative(split, "split")
        _need(any(_under_prefix(split, p) or _under_prefix(p, split)
                  for p in self.allowed_train_prefixes), "split is not an allowed training prefix")
        if dataset == "sc200":
            _need(split == "train" or split.startswith("train/"), "sc200 requires train split")
        else:
            _need(split.split("/")[0].startswith("train") or
                  split.split("/")[0].startswith("chunktrain"), "scpp requires chunk training split")
        labels = spec.get("base_labels")
        _need(isinstance(labels, dict) and labels, "missing projected base_labels")
        self.base_labels = {}
        for relative_path, item in labels.items():
            relative_path = self._geometry_relative(relative_path, require_allowed=False)
            _need(isinstance(item, dict), "invalid base label record")
            self._check_record_geometry(item)
            _inside(self.adapter_root, item["path"], "base label path")
            _digest(item.get("sha256"), "base label sha256")
            self.base_labels[relative_path] = dict(item)
        entries = adapter.get("registrations")
        _need(isinstance(entries, dict) and registration in entries, "registration absent from adapter")
        entry = entries[registration]
        _need(isinstance(entry, dict) and entry.get("dataset") == dataset,
              "registration dataset mismatch")
        self.shot = _integer(entry.get("shot"), "shot", 1)
        self.fold = _integer(entry.get("fold"), "fold", 1)
        self.support_sha256 = _digest(entry.get("support_sha256"), "support_sha256")
        if k_shot is not None:
            _need(k_shot == self.shot, "k_shot disagrees with registration")
        if fold is not None:
            _need(fold == self.fold, "fold disagrees with registration")
        if seed is not None:
            _need(seed in (self.fold, 10 * self.fold), "seed disagrees with registration fold")
        reg_path = _inside(self.adapter_root, entry["path"], "registration path")
        registry = self._verified_json(reg_path, entry.get("sha256"))
        _need(registry.get("schema") == "pdcat_budget_registration_v1", "invalid registration schema")
        for key, expected in (("dataset", dataset), ("shot", self.shot),
                              ("fold", self.fold), ("support_sha256", self.support_sha256)):
            _need(registry.get(key) == expected, "registration %s mismatch" % key)
        records = registry.get("records")
        _need(isinstance(records, list) and records, "empty registration records")
        self.records = []
        self.class_records = defaultdict(list)
        seen = set()
        for index, record in enumerate(records):
            _need(isinstance(record, dict), "invalid support record")
            raw = _integer(record.get("raw_id"), "raw_id")
            cls = _integer(record.get("basefirst_id"), "basefirst_id")
            _need(len(self.base_class_names) <= cls < len(classes), "support is not a novel class")
            _need(self.raw_map.get(str(raw)) == cls, "support raw/basefirst mapping mismatch")
            rel = self._geometry_relative(record.get("relative_path"))
            self._check_record_geometry(record)
            _integer(record.get("line"), "line", 1)
            positives = _integer(record.get("positive_count"), "positive_count", 1)
            _need(positives <= record["n_points"], "positive_count exceeds n_points")
            _inside(self.adapter_root, record["mask_path"], "support mask path")
            _digest(record.get("mask_sha256"), "mask_sha256")
            _need((raw, rel) not in seen, "duplicate support record")
            seen.add((raw, rel))
            self.records.append(dict(record))
            self.class_records[cls].append(index)
        _need(all(len(v) <= self.shot for v in self.class_records.values()),
              "registration exceeds shot budget for a class")
        self.class_records = dict(self.class_records)
        role = getattr(self, "_holdout_role", None)
        _need(holdout_manifest is None or role in ("train", "heldout"),
              "holdout manifest is unsupported for this dataset")
        _need(role != "heldout" or holdout_manifest is not None, "holdout manifest is required")
        self.holdout_manifest = None
        if holdout_manifest is not None:
            _need(loop == 1, "holdout datasets require loop=1")
            self.holdout_manifest = load_holdout_manifest(
                adapter_path, holdout_manifest, dataset, registration, split)
            _need(self.holdout_manifest["adapter_sha256"] == self.adapter_sha256,
                  "holdout adapter changed during initialization")
            if role == "train":
                base_paths = self.holdout_manifest["train_samples"]
            else:
                base_paths = [row["relative_path"] for row in self.holdout_manifest["heldout_samples"]]
        else:
            base_paths = sorted(self.base_labels)
        self.source_table = {}
        self._base_sources = {}
        self._support_sources = []
        offset = 0
        for rel in base_paths:
            n = self.base_labels[rel]["n_points"]
            sid = len(self.source_table)
            self._base_sources[rel] = sid
            self.source_table[sid] = dict(kind="base", relative_path=rel,
                                          n_points=n, point_offset=offset)
            offset += n
        for index, record in enumerate(self.records if role != "heldout" else []):
            sid = len(self.source_table)
            self._support_sources.append(sid)
            self.source_table[sid] = dict(kind="support", relative_path=record["relative_path"],
                                          record_index=index, n_points=record["n_points"],
                                          point_offset=offset)
            offset += record["n_points"]
        _need(offset < np.iinfo(np.int64).max, "point offset exceeds int64")
        self.epoch = -1 if epoch is None else _integer(epoch, "epoch")
        super().__init__(split=split, data_root=str(self.adapter_root), transform=transform,
                         test_mode=False, test_cfg=None, cache=False,
                         ignore_index=-1, loop=loop)

    @staticmethod
    def _names(value, field):
        _need(isinstance(value, list) and value and
              all(isinstance(x, str) and x for x in value), "%s must be a name list" % field)
        return list(value)

    def _geometry_relative(self, value, require_allowed=True):
        rel = _relative(value, "geometry relative_path")
        if require_allowed:
            _need(any(_under_prefix(rel, p) for p in self.allowed_train_prefixes),
                  "geometry is outside allowed training prefixes")
        _inside(self.geometry_root, rel, "geometry relative_path")
        return rel

    def _check_record_geometry(self, record):
        _integer(record.get("n_points"), "n_points", 1)
        _digest(record.get("coord_sha256"), "coord_sha256")
        _need(isinstance(record.get("scene"), str) and record["scene"], "missing scene")
        _need("relative_chunk" in record, "missing relative_chunk")
        if record["relative_chunk"] is not None:
            _relative(record["relative_chunk"], "relative_chunk")

    def _open_verified(self, path, expected):
        expected = _digest(expected, "file sha256")
        stream = path.open("rb")
        try:
            previous = self._verified.get(str(path))
            if previous is None:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                _need(digest.hexdigest() == expected, "SHA-256 mismatch: %s" % path)
                self._verified[str(path)] = expected
                stream.seek(0)
            else:
                _need(previous == expected, "conflicting SHA-256 for %s" % path)
            return stream
        except Exception:
            stream.close()
            raise

    def _verified_json(self, path, expected):
        with self._open_verified(path, expected) as stream:
            obj = json.load(stream)
        _need(isinstance(obj, dict), "expected JSON object")
        return obj

    def _npy(self, path, expected):
        with self._open_verified(path, expected) as stream:
            arr = np.load(stream, allow_pickle=False)
            _need(isinstance(arr, np.ndarray), "expected a single NPY array")
            return arr

    def _geometry(self, rel, item):
        directory = _inside(self.geometry_root, rel, "geometry relative_path")
        result = {}
        for key, filename in _GEOMETRY.items():
            path = _inside(directory, filename, "geometry filename")
            _need(self.geometry_root in path.parents and path.name == filename,
                  "geometry asset must resolve to its named file within geometry root")
            if key == "coord":
                arr = self._npy(path, item["coord_sha256"])
            else:
                with path.open("rb") as stream:
                    arr = np.load(stream, allow_pickle=False)
            _need(isinstance(arr, np.ndarray) and arr.shape == (item["n_points"], 3)
                  and np.issubdtype(arr.dtype, np.number)
                  and not np.issubdtype(arr.dtype, np.complexfloating)
                  and np.isfinite(arr).all(),
                  "%s must be finite [n_points, 3]" % key)
            result[key] = arr.astype(np.float32)
        result["name"] = PurePosixPath(rel).name
        return result

    def _metadata(self, n, source, labels, positive_kind):
        return dict(ext_point_id=np.arange(n, dtype=np.int64),
                    ext_source_id=np.full(n, source, dtype=np.int64),
                    ext_source_kind=np.where(labels == -1, 0, positive_kind).astype(np.int64),
                    ext_epoch=np.full(n, self.epoch, dtype=np.int64),
                    ext_instance_label=np.full(n, -1, dtype=np.int16),
                    ext_instance_conf=np.zeros(n, dtype=np.float32),
                    ext_instance_valid=np.zeros(n, dtype=np.bool_),
                    anchor_conf=np.zeros(n, dtype=np.float32),
                    anchor_mask=np.zeros(n, dtype=np.bool_))

    def _base(self, rel):
        item = self.base_labels[rel]
        data = self._geometry(rel, item)
        labels = self._npy(_inside(self.adapter_root, item["path"], "base label path"), item["sha256"])
        _need(labels.shape == (item["n_points"],) and np.issubdtype(labels.dtype, np.integer) and
              np.all((labels >= -1) & (labels < len(self.base_class_names))),
              "projected labels must be one-dimensional base IDs or -1")
        data["segment"] = labels.astype(np.int32)
        return data

    def _support(self, index):
        item = self.records[index]
        result = self._geometry(item["relative_path"], item)
        mask = self._npy(_inside(self.adapter_root, item["mask_path"], "mask path"),
                         item["mask_sha256"])
        _need(mask.dtype == np.bool_ and mask.shape == (item["n_points"],),
              "support mask must be a one-dimensional bool array of n_points")
        _need(int(mask.sum()) == item["positive_count"], "support positive_count mismatch")
        result["segment"] = np.where(mask, item["basefirst_id"], -1).astype(np.int32)
        result.update(self._metadata(item["n_points"], self._support_sources[index],
                                     result["segment"], 2))
        return result

    def get_data_name(self, idx):
        return PurePosixPath(self.data_list[idx % len(self.data_list)]).name

    def prepare_train_data(self, idx):
        data = self.get_data(idx)
        transforms = getattr(self.transform, "transforms", None)
        _need(isinstance(transforms, list), "unsupported transform composition")
        for transform in transforms:
            name = type(transform).__name__
            if name in _SAMPLERS:
                _need(isinstance(data.get("coord"), np.ndarray),
                      "sampling must occur before ToTensor")
                _need("all_segment" not in data, "all_segment reserved for point alignment")
                if name == "GridSample":
                    _need(getattr(transform, "mode", None) == "train" and
                          not set(getattr(transform, "keys", ())) &
                          set(self._point_fields + ("all_segment",)),
                          "GridSample must use train mode and omit auxiliary keys")
                if name == "SphereCrop":
                    _need(getattr(transform, "mode", None) in ("random", "center"),
                          "SphereCrop all mode is unsupported")
                n = len(data["coord"])
                original_segment = data["segment"].copy()
                saved = {key: data.pop(key) for key in self._point_fields}
                data["all_segment"] = np.arange(n, dtype=np.int64)
                data = transform(data)
                _need(isinstance(data, dict) and "all_segment" in data,
                      "%s did not preserve point indices" % name)
                chosen = data.pop("all_segment")
                _need(isinstance(chosen, np.ndarray) and chosen.ndim == 1 and
                      np.issubdtype(chosen.dtype, np.integer) and len(chosen) == len(data["coord"])
                      and np.all((chosen >= 0) & (chosen < n)), "invalid point indices after " + name)
                _need(np.array_equal(data["segment"], original_segment[chosen]),
                      "segment/point indices lost alignment in " + name)
                data.update({key: value[chosen] for key, value in saved.items()})
            elif name == "Collect":
                saved = {key: data[key] for key in self._point_fields}
                data = transform(data)
                _need(isinstance(data, dict), "Collect must return a dictionary")
                data.update(saved)
            else:
                _need(name in _PRESERVING, "unsupported point transform: " + name)
                n = len(data["coord"])
                data = transform(data)
                _need(isinstance(data, dict) and len(data["coord"]) == n and
                      all(key in data and len(data[key]) == n for key in self._point_fields),
                      "point metadata lost in " + name)
        return data


@DATASETS.register_module()
class PDCATStrictSupportDataset(_StrictDataset):
    def get_data_list(self):
        return [record["relative_path"] for record in self.records]

    def get_data(self, idx):
        return self._support(idx % len(self.records))


@DATASETS.register_module()
class PDCATTrainingHoldoutDataset(_StrictDataset):
    """Original training scenes with projected base labels and no mixed supervision."""

    _holdout_role = "heldout"
    _point_fields = ("ext_point_id", "ext_source_id")

    def __init__(self, *args, holdout_manifest=None, **kwargs):
        super().__init__(*args, holdout_manifest=holdout_manifest, **kwargs)
        self.num_base_classes = len(self.base_class_names)
        self.class_names = list(self.base_class_names)

    def get_data_list(self):
        return [row["relative_path"] for row in self.holdout_manifest["heldout_samples"]]

    def get_data(self, idx):
        rel = self.data_list[idx % len(self.data_list)]
        data = self._base(rel)
        n = self.base_labels[rel]["n_points"]
        data["ext_point_id"] = np.arange(n, dtype=np.int64)
        data["ext_source_id"] = np.full(n, self._base_sources[rel], dtype=np.int64)
        return data


@DATASETS.register_module()
class PDCATStrictTrainDataset(_StrictDataset):
    _holdout_role = "train"

    def __init__(self, *args, nb_mix_blks=3, support_plan=None,
                 anchor_bank=None, instance_evidence_dir=None, require_bank=False, **kwargs):
        self.nb_mix_blks = _integer(nb_mix_blks, "nb_mix_blks")
        _need(self.nb_mix_blks <= 3, "nb_mix_blks may not exceed 3")
        _need(isinstance(require_bank, bool), "require_bank must be bool")
        _need(not require_bank or (anchor_bank is not None and instance_evidence_dir is not None),
              "required budget anchor bank and instance evidence are missing")
        super().__init__(*args, **kwargs)
        _need(self.nb_mix_blks <= len(self.class_records), "not enough distinct registered novel classes")
        self.support_plan = None
        if support_plan is not None:
            path = _inside_arg(self.adapter_root, support_plan, "support_plan")
            plan = _read_json(path)
            _need(plan.get("schema") == "pdcat_support_plan_v1", "invalid support plan schema")
            plan_epoch = _integer(plan.get("epoch"), "support plan epoch")
            _need(self.epoch in (-1, plan_epoch), "epoch disagrees with support plan")
            samples = plan.get("samples")
            _need(isinstance(samples, list) and len(samples) == len(self),
                  "support plan must have one sample per dataset index including loop")
            fixed = []
            for sample in samples:
                _need(isinstance(sample, list) and len(sample) == self.nb_mix_blks,
                      "support plan slot count mismatch")
                indices = tuple(_integer(i, "record index") for i in sample)
                _need(all(i < len(self.records) for i in indices), "support plan record out of bounds")
                labels = [self.records[i]["basefirst_id"] for i in indices]
                _need(len(set(labels)) == len(labels), "support plan repeats a class")
                fixed.append(indices)
            self.epoch = plan_epoch
            self.support_plan = tuple(fixed)
        self._bank = None
        if anchor_bank is not None:
            self._load_bank(anchor_bank)
        self._instance_bank = None
        if instance_evidence_dir is not None:
            self._load_instance_bank(instance_evidence_dir, require_bank)

    def get_data_list(self):
        if self.holdout_manifest is not None:
            return list(self.holdout_manifest["train_samples"])
        if self.dataset == "scpp":
            _need(self.split.split("/")[0] != "train",
                  "scpp training requires the chunktrain split, not full train scenes")
        paths = sorted(rel for rel in self.base_labels
                       if _under_prefix(rel, self.split) and
                       any(_under_prefix(rel, p) for p in self.allowed_train_prefixes))
        _need(paths, "no projected base labels match the requested training split")
        return paths

    def _load_bank(self, value):
        root = _inside_arg(self.adapter_root, value, "anchor_bank")
        manifest = _read_json(_inside(root, "manifest.json", "anchor manifest"))
        _need(manifest.get("schema") == "pdcat_budget_anchor_bank_v1" and
              manifest.get("complete") is True,
              "anchor bank lacks complete budget attestation schema")
        for key, expected in (("adapter_sha256", self.adapter_sha256),
                              ("dataset", self.dataset), ("registration", self.registration_name),
                              ("shot", self.shot), ("fold", self.fold),
                              ("support_sha256", self.support_sha256)):
            _need(manifest.get(key) == expected, "anchor bank %s mismatch" % key)
        records = manifest.get("records")
        _need(isinstance(records, dict), "anchor records must be a mapping")
        for rel in self.data_list:
            _need(rel in records and isinstance(records[rel], dict),
                  "anchor bank missing selected training scene: %s" % rel)
            entry, base = records[rel], self.base_labels[rel]
            _need(entry.get("n_points") == base["n_points"] and
                  entry.get("coord_sha256") == base["coord_sha256"] and
                  entry.get("base_sha256") == base["sha256"], "anchor scene binding mismatch")
            _inside(root, entry["path"], "anchor path")
            _digest(entry.get("sha256"), "anchor sha256")
        self._bank = (root, records)

    def _load_instance_bank(self, value, require_bank):
        root = Path(value)
        _need(".." not in root.parts, "instance_evidence_dir contains path traversal")
        if root.is_absolute():
            root = root.resolve()
        else:
            root = _inside(self.adapter_root, str(value), "instance_evidence_dir")
        _need(root.is_dir(), "instance_evidence_dir must be an existing directory")
        _need(root != self.geometry_root and self.geometry_root not in root.parents and
              root not in self.geometry_root.parents,
              "instance evidence and original geometry roots must be disjoint")
        manifest = _read_json(_inside(root, "manifest.json", "instance evidence manifest"))
        _need(manifest.get("schema") == "pdcat_instance_evidence_v1" and
              manifest.get("complete") is True,
              "instance evidence lacks complete budget attestation schema")
        for key, expected in (("adapter_sha256", self.adapter_sha256),
                              ("dataset", self.dataset), ("registration", self.registration_name),
                              ("shot", self.shot), ("fold", self.fold),
                              ("support_sha256", self.support_sha256), ("classes", self.classes)):
            _need(manifest.get(key) == expected, "instance evidence %s mismatch" % key)
        records = manifest.get("records")
        _need(isinstance(records, dict), "instance evidence records must be a mapping")
        required = {rel: (self.base_labels[rel]["n_points"], self.base_labels[rel]["coord_sha256"])
                    for rel in self.data_list}
        for item in self.records:
            rel = item["relative_path"]
            identity = (item["n_points"], item["coord_sha256"])
            _need(rel not in required or required[rel] == identity,
                  "conflicting geometry identity for instance evidence")
            required[rel] = identity
        valid_total = 0
        for rel, (n_points, coord_sha256) in required.items():
            _need(rel in records and isinstance(records[rel], dict),
                  "instance evidence missing selected scene: %s" % rel)
            entry = records[rel]
            _need(_integer(entry.get("n_points"), "instance n_points", 1) == n_points and
                  entry.get("coord_sha256") == coord_sha256,
                  "instance evidence scene binding mismatch")
            count = _integer(entry.get("valid_count"), "instance valid_count")
            _need(count <= n_points, "instance valid_count exceeds n_points")
            valid_total += count
            _inside(root, entry["path"], "instance evidence path")
            _digest(entry.get("sha256"), "instance evidence sha256")
        _need(not require_bank or valid_total > 0,
              "required instance evidence is globally invalid")
        self._instance_bank = (root, records)

    def _overlay_instance(self, rel, data):
        if self._instance_bank is None:
            return
        root, records = self._instance_bank
        item = records[rel]
        path = _inside(root, item["path"], "instance evidence path")
        with self._open_verified(path, item["sha256"]) as stream:
            with np.load(stream, allow_pickle=False) as arrays:
                _need(set(arrays.files) == {"instance_label", "instance_conf", "instance_valid"},
                      "invalid instance evidence NPZ fields")
                labels = arrays["instance_label"]
                confidence = arrays["instance_conf"]
                valid = arrays["instance_valid"]
        n = len(data["coord"])
        _need(labels.dtype == np.int16 and labels.shape == (n,) and
              np.all((labels >= -1) & (labels < len(self.classes))),
              "invalid base-first instance labels")
        _need(confidence.dtype == np.float32 and confidence.shape == (n,) and
              np.isfinite(confidence).all() and np.all((confidence >= 0) & (confidence <= 1)),
              "invalid instance confidence")
        _need(valid.dtype == np.bool_ and valid.shape == (n,) and
              int(valid.sum()) == item["valid_count"] and np.all(labels[valid] >= 0),
              "invalid instance validity or valid_count")
        data["ext_instance_label"] = np.where(valid, labels, -1).astype(np.int16)
        data["ext_instance_conf"] = np.where(valid, confidence, 0).astype(np.float32)
        data["ext_instance_valid"] = valid.copy()

    def _overlay_bank(self, rel, data):
        if self._bank is None:
            return
        root, records = self._bank
        item = records[rel]
        path = _inside(root, item["path"], "anchor path")
        with self._open_verified(path, item["sha256"]) as stream:
            with np.load(stream, allow_pickle=False) as arrays:
                _need(set(arrays.files) == {"segment", "confidence"}, "invalid anchor NPZ fields")
                labels, confidence = arrays["segment"], arrays["confidence"]
        n = len(data["segment"])
        _need(labels.shape == (n,) and np.issubdtype(labels.dtype, np.integer) and
              np.all((labels >= -1) & (labels < len(self.classes))), "invalid anchor labels")
        _need(confidence.shape == (n,) and np.issubdtype(confidence.dtype, np.number) and
              np.isfinite(confidence).all() and np.all((confidence >= 0) & (confidence <= 1)),
              "invalid anchor confidence")
        use = (data["segment"] == -1) & (labels >= 0)
        data["segment"][use] = labels[use]
        data["ext_source_kind"][use] = 3
        data["anchor_conf"][use] = confidence[use]
        data["anchor_mask"][use] = True

    def _select_records(self, idx):
        if self.support_plan is not None:
            _need(0 <= idx < len(self.support_plan), "dataset index outside support plan")
            return self.support_plan[idx]
        classes = random.sample(list(self.class_records), self.nb_mix_blks)
        return tuple(random.sample(self.class_records[cls], 1)[0] for cls in classes)

    def get_data(self, idx):
        rel = self.data_list[idx % len(self.data_list)]
        item = self.base_labels[rel]
        data = self._base(rel)
        data.update(self._metadata(item["n_points"], self._base_sources[rel], data["segment"], 1))
        self._overlay_bank(rel, data)
        self._overlay_instance(rel, data)
        data["mask"] = np.ones(item["n_points"], dtype=np.int32)
        original_coords = data["coord"]
        floor = original_coords[:, 2].min()
        edges = ["bottom", "right", "top", "left"]
        parts = {key: [data[key]] for key in ("coord", "color", "normal", "segment", "mask") + _EXT + _AUX}
        for index in self._select_records(idx):
            patch = self._support(index)
            self._overlay_instance(self.records[index]["relative_path"], patch)
            coords = patch["coord"]
            foreground = patch["segment"] >= 0
            target = coords[foreground]
            half = (coords.max(axis=0) - coords.min(axis=0)) / 2
            center = (target.max(axis=0) + target.min(axis=0)) / 2
            selected = ((np.abs(coords[:, 0] - center[0]) <= half[0] / 2) &
                        (np.abs(coords[:, 1] - center[1]) <= half[1] / 2))
            if np.count_nonzero(selected & foreground) < 0.1 * np.count_nonzero(foreground):
                center = coords[np.random.choice(np.flatnonzero(foreground))]
                selected = ((np.abs(coords[:, 0] - center[0]) <= half[0] / 2) &
                            (np.abs(coords[:, 1] - center[1]) <= half[1] / 2))
            cropped = coords[selected].copy()
            _need(len(cropped) > 0 and np.any(foreground[selected]), "support crop has no positive points")
            edge = random.choice(edges)
            edges.remove(edge)
            if edge == "bottom":
                base, instance = original_coords[np.argmin(original_coords[:, 1])], cropped[np.argmax(cropped[:, 1])]
            elif edge == "right":
                base, instance = original_coords[np.argmax(original_coords[:, 0])], cropped[np.argmin(cropped[:, 0])]
            elif edge == "top":
                base, instance = original_coords[np.argmax(original_coords[:, 1])], cropped[np.argmin(cropped[:, 1])]
            else:
                base, instance = original_coords[np.argmin(original_coords[:, 0])], cropped[np.argmax(cropped[:, 0])]
            cropped[:, :2] += base[:2] - instance[:2]
            cropped[:, 2] += floor - cropped[:, 2].min()
            parts["coord"].append(cropped)
            parts["mask"].append(np.zeros(len(cropped), dtype=np.int32))
            for key in ("color", "normal", "segment") + _EXT + _AUX:
                parts[key].append(patch[key][selected])
        data.update({key: np.concatenate(value, axis=0) for key, value in parts.items()})
        return data
