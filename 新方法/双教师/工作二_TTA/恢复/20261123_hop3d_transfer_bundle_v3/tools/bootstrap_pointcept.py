"""Minimal, recorded Pointcept import bootstrap for the HOP3D readout.

Only the modules needed by RegisTrainSegmentor + the PT-v3m1 backbone and by
the geometry-only DefaultDataset path are imported.  The heavy package
``pointcept/models/__init__.py`` (which registers unrelated backbones and may
import pointops / ppt / PLA extensions) and ``pointcept/datasets/__init__.py``
are deliberately not executed.  Config files must always be read with
``import_custom_modules=False`` so the training-only custom extension is not
imported.

This helper does not modify any source file.  Every module that is loaded is
recorded with its resolved path and SHA-256 so the caller can bind it to the
sealed source inventory.
"""
import hashlib
import importlib
import sys
import types
from pathlib import Path


# Packages whose __init__.py is replaced by a synthetic namespace module.
SKIPPED_PACKAGE_INITS = (
    ("pointcept.models", "pointcept/models"),
    ("pointcept.models.utils", "pointcept/models/utils"),
    ("pointcept.models.point_transformer_v3", "pointcept/models/point_transformer_v3"),
    ("pointcept.datasets", "pointcept/datasets"),
)

# Exact module files loaded, in dependency order.
EXACT_MODULES = (
    "pointcept.utils.registry",
    "pointcept.utils.path",
    "pointcept.utils.logger",
    "pointcept.utils.cache",
    "pointcept.utils.config",
    "pointcept.models.builder",
    "pointcept.models.losses",
    "pointcept.models.modules",
    "pointcept.models.utils.structure",
    "pointcept.models.default",
    "pointcept.models.point_transformer_v3.point_transformer_v3m1_base",
    "pointcept.datasets.builder",
    "pointcept.datasets.transform",
    "pointcept.datasets.defaults",
    "pointcept.datasets.utils",
)


class BootstrapError(RuntimeError):
    """The recorded minimal import graph could not be established."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _synthetic(name, directory):
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]
    module.__package__ = name
    module.__file__ = str(directory / "__init__.py")
    sys.modules[name] = module
    parent, _, leaf = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], leaf, module)
    return module


def _within(path, root):
    return path == root or root in path.parents


def _current_pointcept_modules(repo):
    rows, namespaces, bad = {}, {}, []
    reference = (repo / "pointcept").resolve()
    for name, module in sorted(sys.modules.items()):
        if name != "pointcept" and not name.startswith("pointcept."):
            continue
        location = getattr(module, "__file__", None)
        if location is None:
            paths = getattr(module, "__path__", None)
            if paths is None:
                continue
            resolved_paths = [Path(value).resolve() for value in tuple(paths)]
            if not resolved_paths or any(not _within(value, reference) for value in resolved_paths):
                bad.append({"module": name, "namespace_paths": [str(value) for value in resolved_paths]})
                continue
            namespaces[name] = [str(value) for value in resolved_paths]
            continue
        resolved = Path(location).resolve()
        if not _within(resolved, reference):
            bad.append({"module": name, "path": str(resolved)})
            continue
        rows[name] = str(resolved)
    if bad:
        raise BootstrapError("a different Pointcept checkout is already imported: %s" % bad)
    return rows, namespaces


def bootstrap(repo, mode="normal"):
    """Import the recorded graph and return a JSON-safe report.

    ``normal`` executes the real package __init__ files (validated on the
    recovery environment) and is the default.  ``minimal`` is a recorded
    fallback that skips the heavy ``pointcept.models`` / ``pointcept.datasets``
    inits and loads only the exact modules required by RegisTrainSegmentor and
    PT-v3m1.  Neither mode changes any source file or the model definition.
    """
    repo = Path(repo).resolve()
    if mode not in ("normal", "minimal"):
        raise BootstrapError("mode must be normal or minimal")
    if not (repo / "pointcept" / "models" / "default.py").is_file():
        raise BootstrapError("source root lacks pointcept/models/default.py: " + str(repo))
    text = str(repo)
    if text not in sys.path:
        sys.path.insert(0, text)

    if mode == "normal":
        importlib.import_module("pointcept")
        importlib.import_module("pointcept.models")
        importlib.import_module("pointcept.datasets")
        for name in ("pointcept.models.default",
                     "pointcept.models.point_transformer_v3.point_transformer_v3m1_base",
                     "pointcept.datasets.defaults",
                     "pointcept.datasets.utils"):
            if name not in sys.modules:
                importlib.import_module(name)
    else:
        # pointcept/__init__.py is empty in the sealed checkout; import it normally.
        importlib.import_module("pointcept")
        for name, relative in SKIPPED_PACKAGE_INITS:
            if name not in sys.modules:
                _synthetic(name, repo / relative)
        for name in EXACT_MODULES:
            if name not in sys.modules:
                importlib.import_module(name)

    builder = sys.modules["pointcept.models.builder"]
    default = sys.modules["pointcept.models.default"]
    datasets_builder = sys.modules["pointcept.datasets.builder"]
    datasets_utils = sys.modules["pointcept.datasets.utils"]
    models_pkg = sys.modules["pointcept.models"]
    datasets_pkg = sys.modules["pointcept.datasets"]
    # ``from pointcept.models import build_model`` is used by the sealed
    # extractor; satisfy it without re-executing the package __init__.
    models_pkg.build_model = builder.build_model
    models_pkg.MODELS = builder.MODELS
    datasets_pkg.build_dataset = datasets_builder.build_dataset
    datasets_pkg.collate_fn = datasets_utils.collate_fn

    if not hasattr(default, "RegisTrainSegmentor"):
        raise BootstrapError("RegisTrainSegmentor was not defined by pointcept.models.default")
    registry = getattr(builder, "MODELS", None)
    registered = getattr(registry, "_module_dict", None)
    if isinstance(registered, dict):
        if "PT-v3m1" not in registered:
            raise BootstrapError("PT-v3m1 was not registered by the loaded backbone module")
        if "RegisTrainSegmentor" not in registered:
            raise BootstrapError("RegisTrainSegmentor was not registered")

    modules, namespaces = _current_pointcept_modules(repo)
    loaded = {}
    for name in EXACT_MODULES + tuple(modules):
        module = sys.modules.get(name)
        location = getattr(module, "__file__", None) if module is not None else None
        if location is None:
            continue
        path = Path(location).resolve()
        loaded[name] = {"path": str(path), "sha256": _sha256(path)}
    return {
        "schema_version": 1,
        "kind": "minimal_recorded_pointcept_bootstrap",
        "mode": mode,
        "source_root": str(repo),
        "skipped_package_inits": [name for name, _ in SKIPPED_PACKAGE_INITS] if mode == "minimal" else [],
        "exact_modules": list(EXACT_MODULES),
        "modules": loaded,
        "namespace_modules": namespaces,
        "module_count": len(loaded),
        "namespace_count": len(namespaces),
        "config_import_custom_modules": False,
        "python": sys.version,
        "official_hop3d_byte_snapshot_claimed": False,
    }


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(bootstrap(args.repo), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
