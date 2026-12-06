"""Dataset-neutral, provenance-checked frozen-student extractor factory."""
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys
import types


_PP_PATH = Path(__file__).resolve().with_name("feature_io.py")
_PP_SHA256 = "9ed8af83602747232c32526a135a35ba078828feb1e4cd7fad7b0387565c3fef"
_pp_bytes = _PP_PATH.read_bytes()
if hashlib.sha256(_pp_bytes).hexdigest() != _PP_SHA256:
    raise RuntimeError("ScanNet++ extractor SHA-256 mismatch")
pp_io = types.ModuleType("_audited_scannetpp_feature_io")
pp_io.__file__ = str(_PP_PATH)
exec(compile(_pp_bytes, str(_PP_PATH), "exec"), pp_io.__dict__)


class SourceIOError(ValueError):
    """Invalid source identity or unauthorized query-label access."""


_PARENT_SHA256 = "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360"
_REQUIRED_COMMON = frozenset((
    "pointcept/datasets/defaults.py", "pointcept/datasets/transform.py",
    "pointcept/datasets/utils.py", "pointcept/models/default.py", "pointcept/engines/test.py",
))
_REQUIRED_DATASET = {
    "scpp": frozenset(("pointcept/datasets/scannetpp.py",
                       "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py")),
    "sc200": frozenset(("pointcept/datasets/scannet.py",
                        "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py")),
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise SourceIOError(message)


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _within(path, root):
    return path == root or root in path.parents


def _entry(ctx):
    _require(isinstance(ctx, dict) and isinstance(ctx.get("entry"), dict), "missing entry")
    entry = ctx["entry"]
    dataset = entry.get("dataset")
    _require(dataset in _REQUIRED_DATASET, "unsupported dataset")
    classes = (30, 12) if dataset == "scpp" else (57, 12)
    _require((_integer(entry.get("num_classes")) and _integer(entry.get("num_base"))
              and (entry["num_classes"], entry["num_base"]) == classes), "class count mismatch")
    _require(_integer(entry.get("shot")) and entry["shot"] in (1, 5), "invalid shot")
    _require(_integer(entry.get("regis")) and entry["regis"] in range(1, 6), "invalid regis")
    return entry


def physical_group(ctx, scene):
    """Group ScanNet200 scans by room and ScanNet++ chunks by source scene."""
    entry = _entry(ctx)
    if entry["dataset"] == "scpp":
        try:
            return pp_io.parent_scene(scene)
        except pp_io.ProtocolError as exc:
            raise SourceIOError("invalid ScanNet++ scene") from exc
    _require(isinstance(scene, str) and re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", scene),
             "invalid ScanNet200 scene")
    return scene[:9]


def _root_and_sources(config_path, entry):
    dataset_file = "pointcept/datasets/" + ("scannetpp.py" if entry["dataset"] == "scpp" else "scannet.py")
    roots = [p for p in config_path.resolve().parents if (p / dataset_file).is_file()]
    _require(bool(roots), "config is not inside a source checkout")
    root = roots[0]
    expected = entry.get("source_sha256")
    _require(isinstance(expected, dict) and _REQUIRED_COMMON | _REQUIRED_DATASET[entry["dataset"]] <= set(expected),
             "source SHA ledger is incomplete")
    for relative, digest in expected.items():
        _require(isinstance(relative, str) and isinstance(digest, str)
                 and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid source SHA entry")
        part = PurePosixPath(relative)
        _require(not part.is_absolute() and ".." not in part.parts and "\\" not in relative
                 and str(part) == relative and part.parts[0] == "pointcept", "invalid source path")
        path = (root / relative).resolve()
        _require(_within(path, root.resolve()) and path.is_file(), "source path escapes checkout or is missing")
        _require(_sha256(path) == digest, "source SHA mismatch: " + relative)
    return root


def _config_checks(extractor, entry):
    """Accept only the sealed HOP3D REGISTrain configuration.

    The sealed ledger declares the exact trainer type per checkpoint.  Two
    trainer types occur in the HOP3D reproduction; the shared accumulation
    trainer is accepted only because the training dataset is REGISTrain and no
    anchor / dual-teacher dataset fields exist.  HOP3D-native VLM calibration,
    entropy and orthogonality terms are not inspected or disabled here.
    """
    cfg = extractor.cfg
    regis = entry["regis"]
    shot = entry["shot"]
    expected_train = "ScanNetPPDataset_REGISTrain" if entry["dataset"] == "scpp" else "ScanNet200Dataset_REGISTrain"
    expected_regis = "ScanNetPPDataset_REGIS" if entry["dataset"] == "scpp" else "ScanNet200Dataset_REGIS"
    expected_split = pp_io.TRAIN_SPLIT if entry["dataset"] == "scpp" else "train"
    allowed_trainers = ("GFS_VL_Trainer", "GFS_VL_DualTeacherAccum_Trainer")
    try:
        declared_trainer = entry.get("trainer_type")
        _require(declared_trainer in allowed_trainers, "invalid declared trainer type")
        _require(cfg.train.type == declared_trainer, "trainer type differs from sealed ledger")
        _require(entry.get("training_type") == expected_train, "declared training dataset type mismatch")
        _require(cfg.data.train.type == expected_train, "not the REGISTrain training dataset")
        _require("dual_teacher_strict" not in cfg.data.train, "dual-teacher strict flag must be absent")
        for key in cfg.data.train.keys():
            lowered = str(key).lower()
            _require("anchor" not in lowered and "dual_teacher" not in lowered,
                     "dual-teacher anchor configuration present: " + str(key))
        _require(entry.get("teacher_control") == "no_extra_dualteacher_anchor",
                 "teacher control declaration mismatch")
        _require(entry.get("dual_teacher_strict") is False and entry.get("anchor_path") is None,
                 "ledger marks dual-teacher strict or anchor")
        _require(cfg.k_shot == shot and list(cfg.regis_train_list) == ["regis%d" % regis],
                 "config shot/regis mismatch")
        registration = cfg.data["regis%d" % regis]
        _require(registration.type == expected_regis and registration.seed == regis * 10
                 and registration.k_shot == shot and registration.split == expected_split,
                 "config registration mismatch")
        assertions = entry.get("teacher_assertions") or {}
        _require(isinstance(assertions, dict), "teacher assertions must be an object")
        for path, expected in assertions.items():
            _require(isinstance(path, str) and path
                     and isinstance(expected, (bool, int, float, str)),
                     "invalid teacher assertion")
            value = cfg
            for part in path.split("."):
                value = value[part]
            _require(value == expected, "teacher assertion mismatch: " + path)
    except (KeyError, AttributeError, TypeError) as exc:
        raise SourceIOError("incomplete training configuration") from exc


class _NoQueryLabels:
    """Expose extractor API while refusing the evaluator-only label method."""
    def __init__(self, extractor):
        self._extractor = extractor

    def __getattr__(self, name):
        return getattr(self._extractor, name)

    def load_eval_labels(self, *args, **kwargs):
        raise SourceIOError("query ground-truth labels are forbidden")


def create_extractor(ctx):
    """Construct a provenance-checked extractor without loading its model."""
    entry = _entry(ctx)
    gpu, seed = ctx.get("physical_gpu"), ctx.get("seed")
    _require(_integer(gpu) and gpu >= 0 and _integer(seed) and seed >= 0,
             "physical_gpu and seed must be nonnegative integers")
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        device = "cuda:%d" % gpu
    else:
        devices = [value.strip() for value in visible.split(",")]
        _require(str(gpu) in devices and devices.count(str(gpu)) == 1,
                 "physical GPU not unambiguously visible")
        device = "cuda:%d" % devices.index(str(gpu))
    paths = {}
    for name in ("config", "checkpoint", "support"):
        value, digest = entry.get(name + "_path"), entry.get(name + "_sha256")
        _require(isinstance(value, str) and value and isinstance(digest, str)
                 and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid %s identity" % name)
        paths[name] = Path(value).resolve()
        _require(paths[name].is_file(), "%s file missing" % name)
    root = _root_and_sources(paths["config"], entry)
    reference = (root / "pointcept").resolve()
    for name, module in tuple(sys.modules.items()):
        if name != "pointcept" and not name.startswith("pointcept."):
            continue
        location = getattr(module, "__file__", None)
        if location is None:
            namespace_paths = getattr(module, "__path__", None)
            _require(namespace_paths is not None and len(tuple(namespace_paths)) > 0,
                     "imported Pointcept namespace has no path: " + name)
            for value in tuple(namespace_paths):
                _require(_within(Path(value).resolve(), reference),
                         "a different Pointcept checkout namespace is imported: " + name)
            continue
        _require(_within(Path(location).resolve(), reference),
                 "a different Pointcept checkout is already imported: " + name)
    _require(_sha256(paths["config"]) == entry["config_sha256"], "config SHA mismatch")
    _require(_sha256(paths["support"]) == entry["support_sha256"], "support SHA mismatch")
    _require(_sha256(pp_io._PARENT_PATH) == _PARENT_SHA256, "parent extractor SHA mismatch")
    kwargs = dict(device=device, seed=seed)
    if entry["dataset"] == "scpp":
        kwargs["expected_metadata"] = dict(shot=entry["shot"], regis=entry["regis"],
                                           config_sha256=entry["config_sha256"],
                                           checkpoint_sha256=entry["checkpoint_sha256"],
                                           support_sha256=entry["support_sha256"])
        cls = pp_io.FrozenExtractor
    else:
        cls = pp_io._parent.FrozenExtractor
    extractor = cls(str(paths["config"]), str(paths["checkpoint"]), **kwargs)
    _require(Path(extractor.root).resolve() == root.resolve(), "extractor source root mismatch")
    _require(Path(extractor.config_path).resolve() == paths["config"]
             and Path(extractor.weight_path).resolve() == paths["checkpoint"], "config/checkpoint path mismatch")
    _require(extractor.config_sha256 == entry["config_sha256"]
             and extractor.checkpoint_sha256 == entry["checkpoint_sha256"], "config/checkpoint SHA mismatch")
    _require(extractor.num_classes == entry["num_classes"] and extractor.num_base == entry["num_base"]
             and extractor.shot == entry["shot"] and extractor.regis == entry["regis"], "extractor identity mismatch")
    manifest = extractor.support_manifest
    _require(Path(manifest["path"]).resolve() == paths["support"]
             and manifest["sha256"] == entry["support_sha256"], "support manifest identity mismatch")
    _require(all(extractor.source_sha256.get(key) == value
                 for key, value in entry["source_sha256"].items() if key in extractor.source_sha256),
             "extractor source SHA mismatch")
    _require(set(extractor.source_sha256) <= set(entry["source_sha256"]), "extractor source ledger incomplete")
    _config_checks(extractor, entry)
    return _NoQueryLabels(extractor) if entry["dataset"] == "sc200" else extractor
