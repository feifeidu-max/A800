"""Run the frozen prefix probe with one read-only spconv observer attachment.

No frozen files are edited. Explicit pinned author modules only. The source
constructor is temporarily wrapped: attach AFTER its original __init__ returns,
BEFORE any source inference. Both existing prefix forwards run unchanged. Hooks
and the constructor patch are removed in finally. 0/2 retain the prefix's science
outcome; 1 means execution/instrumentation failure. --self-test uses stdlib fakes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import wraps
import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import traceback
import json
from types import SimpleNamespace

sys.dont_write_bytecode = True
PINNED = {
    "probe_formal_source_prefix.py": "56e2db1594ffd8528d02a62f942d99e8ed2c1132b48b5d23963855fe4e8d7ec3",
    "spconv_algorithm_observer.py": "3b1cad349d918153d1e8be11005bdeb9585d5d920e779762126ddfd021f050b5",
    "live_model.py": "16248539729bfffd03a4f597d2aebecc2b6a92bb13f2169b857a314c2daa09e4",
    "run_frozen_head_predictions.py": "07a09e280afc9815d5247051744ac74edbcc12882c5e4c2377d1aaa3f784c880",
}
PREFIX_ARGS = ("code-root", "prediction-code-root", "linear-code-root", "registry", "predictions", "repository",
    "source-config", "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
    "shared-forward-root", "shared-forward-evidence", "score-report", "score-audit", "out")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def authored(path, module_name, *, register=False):
    """live_model is registered under the exact name pred.old_code reuses."""
    path = Path(path).resolve()
    require(sha(path) == PINNED[path.name], "Frozen source hash differs: " + str(path))
    existing = sys.modules.get(module_name)
    if existing is not None:
        require(Path(existing.__file__).resolve() == path, "Conflicting authored import: " + module_name)
        return existing
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if register and sys.modules.get(module_name) is module:
            del sys.modules[module_name]
        raise
    return module


class ConstructorObserver:
    """Scoped one-source patch; never wraps infer_fragment or replaces outputs."""
    def __init__(self, source_class, observer_factory):
        self.source_class, self.factory = source_class, observer_factory
        self.original = None
        self.observer = None
        self.source_count = 0
        self.attach_count = 0
        self.events = []
        self.cleanup_errors = []
        self.restored = False

    def __enter__(self):
        require(self.original is None, "Observer constructor context cannot be re-entered")
        self.original = self.source_class.__init__
        original, owner = self.original, self
        @wraps(original)
        def observed_init(source, *args, **kwargs):
            original(source, *args, **kwargs)
            owner.source_count += 1
            owner.events.append(dict(event="original_source_init_returned", source_count=owner.source_count))
            require(owner.source_count == 1, "The prefix observer permits exactly one constructed source")
            owner.observer = owner.factory()
            # Keep the instance before attach so partial-install exceptions still
            # run remove(). The pinned observer's attach also cleans itself.
            owner.events.append(dict(event="observer_attach_start", tag="first_fragment"))
            owner.observer.attach(source.model, tag="first_fragment")
            owner.attach_count += 1
            owner.events.append(dict(event="observer_attached", attach_count=owner.attach_count,
                                     covers="both existing prefix source.infer_fragment calls"))
        self.source_class.__init__ = observed_init
        self.events.append(dict(event="constructor_patch_installed"))
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.observer is not None:
                try:
                    self.observer.remove()
                    self.events.append(dict(event="observer_removed"))
                except BaseException as cleanup:
                    self.cleanup_errors.append(dict(type=type(cleanup).__name__, message=str(cleanup)))
        finally:
            self.source_class.__init__ = self.original
            self.restored = self.source_class.__init__ is self.original
            self.events.append(dict(event="constructor_patch_restored", restored=self.restored))
        return False


def call_prefix(prefix, args, output, report, patch):
    """Shared by production and CPU fakes. Exceptions propagate after cleanup."""
    with patch:
        code = prefix.run(args, output, report)
        require(type(code) is int and code in (0, 1, 2), "Unexpected prefix return code")
        require(patch.source_count == patch.attach_count == 1, "Prefix did not attach exactly once to its source")
    require(patch.restored and not patch.cleanup_errors, "Observer cleanup failed: " + str(patch.cleanup_errors))
    return code


def error_record(exc):
    return dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=10))


def run(args):
    paths = {
        "probe_formal_source_prefix.py": Path(args.prefix_code_root).resolve() / "probe_formal_source_prefix.py",
        "spconv_algorithm_observer.py": Path(args.observer_code_root).resolve() / "spconv_algorithm_observer.py",
        "live_model.py": Path(args.code_root).resolve() / "live_model.py",
        "run_frozen_head_predictions.py": Path(args.prediction_code_root).resolve() / "run_frozen_head_predictions.py",
    }
    for name, path in paths.items():
        require(sha(path) == PINNED[name], "Frozen source hash differs: " + str(path))
    prefix = authored(paths["probe_formal_source_prefix.py"], "_observed_frozen_prefix")
    observer_module = authored(paths["spconv_algorithm_observer.py"], "_observed_spconv_algorithm")
    output = Path(args.out).resolve()
    require(not output.exists() and not Path(args.out).is_symlink(), "Use a new output directory for each fresh process")
    for name in ("prefix_code_root", "observer_code_root", "code_root", "prediction_code_root", "linear_code_root",
                 "predictions", "target_root", "shared_forward_root"):
        root = Path(getattr(args, name)).resolve()
        require(output != root and root not in output.parents, "Output must be outside declared input/code directories")
    output.mkdir(parents=True, exist_ok=False)
    forwarded = argparse.Namespace(**{name.replace("-", "_"): getattr(args, name.replace("-", "_")) for name in PREFIX_ARGS},
                                   prefix=args.prefix, self_test=False)
    report = dict(schema="cross_domain_source_prefix_probe_v1", prefix=args.prefix, status="running", complete=False,
                  query_gt_loaded=False, arguments=vars(forwarded), probe_source_sha256=PINNED["probe_formal_source_prefix.py"])
    source_hashes = dict(PINNED, **{"run_observed_prefix.py": sha(__file__)})
    started, code, prefix_code, patch = time.perf_counter(), 1, None, None
    observer_report, instrument_error = None, None
    prefix.save_report(output / "prefix_probe.json", report)
    try:
        # No source is built here, no Pointcept/spconv import, no CUDA call. The
        # prefix later imports live_model through pred.old_code; it gets this same
        # module and its existing origin check therefore remains effective.
        live = authored(paths["live_model.py"], "live_model", register=True)
        patch = ConstructorObserver(live.FrozenSource, observer_module.SpconvAlgorithmObserver)
        code = call_prefix(prefix, forwarded, output, report, patch)
        prefix_code = code
    except BaseException as exc:
        report.update(status="failed", outcome="execution_error", complete=False, error=error_record(exc))
        code = 1
    finally:
        # ConstructorObserver exits before this block even on init/attach/forward
        # failure. report() is intentionally called AFTER remove().
        if patch is not None and patch.observer is not None:
            try:
                observer_report = patch.observer.report()
                require(observer_report["attached"] is False and patch.restored and not patch.cleanup_errors,
                        "Observer hooks or constructor restoration incomplete")
                require(observer_report["observer_source_sha256"] == PINNED["spconv_algorithm_observer.py"],
                        "Observer source changed during capture")
            except BaseException as exc:
                instrument_error = error_record(exc)
                code = 1
        try:
            for name, path in paths.items():
                require(sha(path) == PINNED[name], "Source changed during prefix: " + name)
            require(sha(__file__) == source_hashes["run_observed_prefix.py"], "Wrapper source changed during prefix")
        except BaseException as exc:
            instrument_error = error_record(exc)
            code = 1
    report.update(exit_code=prefix_code if prefix_code is not None else code,
                  elapsed_seconds=time.perf_counter() - started)
    prefix.save_report(output / "prefix_probe.json", report)
    combined = deepcopy(report)
    combined.pop("report_sha256", None)
    combined.update(schema="cross_domain_observed_source_prefix_v1", prefix_schema=report["schema"],
        prefix_report_sha256=report["report_sha256"], prefix_report_file_sha256=sha(output / "prefix_probe.json"),
        prefix_exit_code=prefix_code, exit_code=code, source_code_sha256=source_hashes,
        observer_report=observer_report, instrumentation_events=[] if patch is None else patch.events,
        constructor_restored=patch is None or patch.restored, attach_count=0 if patch is None else patch.attach_count,
        cleanup_errors=[] if patch is None else patch.cleanup_errors,
        instrumentation_error=instrument_error,
        observation_scope="One attach after original source init; fixed first_fragment tag; module_call/record order distinguish both forwards.",
        instrumentation_limitations=[
            "Tensor hashing copies/synchronizes and may perturb tuner profiling timing; compare equally instrumented fresh processes.",
            "live_model is explicitly imported before prefix.run so its actual class can be scoped; no source is built during that import.",
            "Observer cache hit/descriptor records are observations, not proof of causal algorithm selection or cross-process determinism.",
            "No frozen source file, tensor output, algorithm flag, official prediction or main table is modified."])
    if instrument_error is not None:
        combined.update(status="failed", outcome="instrumentation_error", complete=False)
    prefix.save_report(output / "observed_prefix.json", combined)
    print(json.dumps(dict(status=combined["status"], outcome=combined.get("outcome"), exit_code=code,
        prefix_exit_code=prefix_code, attach_count=combined["attach_count"], out=str(output),
        observer_calls=None if observer_report is None else observer_report.get("observed_calls"),
        report_sha256=combined["report_sha256"])), flush=True)
    return code


def self_test():
    """No torch, numpy, spconv, CUDA, files, or actual prefix.run required."""
    class Model:
        def __init__(self):
            self.hooks = []
        def __call__(self, value):
            for hook in list(self.hooks):
                hook(value)
            return value
    class Source:
        def __init__(self, fail=False):
            if fail:
                raise RuntimeError("fake constructor failure")
            self.model, self.initialized = Model(), True
        def infer_fragment(self, value):
            return self.model(value)
    class Observer:
        def __init__(self, fail_attach=False, fail_remove=False):
            self.model, self.records = None, []
            self.fail_attach, self.fail_remove = fail_attach, fail_remove
        def attach(self, model, *, tag=None):
            self.model, self.tag = model, tag
            model.hooks.append(self.records.append)
            if self.fail_attach:
                raise RuntimeError("fake partial attach failure")
            return self
        def remove(self):
            if self.model is not None:
                self.model.hooks.clear()
            if self.fail_remove:
                raise RuntimeError("fake removal error after clearing")
        def report(self):
            return dict(records=list(self.records), attached=bool(self.model and self.model.hooks))
    original = Source.__init__
    checks = []
    for expected in (0, 2):
        payload = object()
        captured = []
        def fake_run(args, output, report):
            source = Source()
            captured.append(source)
            require(source.initialized and len(source.model.hooks) == 1, "Attach must follow successful init")
            require(source.infer_fragment(payload) is payload and source.infer_fragment(payload) is payload, "Output object changed")
            return expected
        patch = ConstructorObserver(Source, Observer)
        result = call_prefix(SimpleNamespace(run=fake_run), None, None, {}, patch)
        require(result == expected and patch.attach_count == 1 and len(patch.observer.records) == 2
                and not patch.observer.report()["attached"] and Source.__init__ is original,
                "Return code, single attach, or cleanup failed")
        captured[0].infer_fragment(payload)
        require(len(patch.observer.records) == 2, "Hook survived removal")
        checks.append("unchanged_two_forward_outputs_rc%d_single_attach_cleanup" % expected)
    for failure in ("constructor", "attach", "forward", "remove"):
        def bad_run(args, output, report):
            source = Source(fail=failure == "constructor")
            source.infer_fragment("fake_cpu_value")
            if failure == "forward":
                raise RuntimeError("fake forward failure")
            return 2
        patch = ConstructorObserver(Source, lambda: Observer(fail_attach=failure == "attach", fail_remove=failure == "remove"))
        try:
            call_prefix(SimpleNamespace(run=bad_run), None, None, {}, patch)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Missing expected failure: " + failure)
        require(Source.__init__ is original and patch.restored, "Constructor patch leaked: " + failure)
        require(patch.observer is None or not patch.observer.report()["attached"], "Fake hook leaked: " + failure)
        if failure == "constructor":
            require(patch.attach_count == 0 and patch.observer is None, "Observer attached before init completed")
        checks.append(failure + "_failure_restores_constructor_and_hooks")
    return dict(passed=True, checks=checks, fake_cpu_only=True, real_prefix_or_observer_forward=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix-code-root", "observer-code-root") + PREFIX_ARGS:
        parser.add_argument("--" + name)
    parser.add_argument("--prefix", choices=("formal", "diagnostic"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    missing = ["--" + n for n in ("prefix-code-root", "observer-code-root") + PREFIX_ARGS
               if not getattr(args, n.replace("-", "_"))]
    if args.prefix is None:
        missing.append("--prefix")
    if missing:
        parser.error("required: " + ", ".join(missing))
    try:
        return run(args)
    except BaseException as exc:
        print(json.dumps(dict(status="failed", outcome="execution_error", exit_code=1,
                              error=dict(type=type(exc).__name__, message=str(exc)))), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
