"""Fixed-runtime source probe using the unchanged frozen prefix/replay run().

Only the source constructor is temporarily wrapped. Install after original init,
remove in finally, and restore __init__. No infer_fragment/output interception.
A new numerical execution version: historical differences remain rc=2; rc=0 is
NOT a cross-process determinism certificate. Runtime/unknown-key errors are rc=1.
--self-test uses stdlib CPU fakes only; actual runs require explicit author roots.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from functools import wraps
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True
BASES = {
    "prefix": ("probe_formal_source_prefix.py", "56e2db1594ffd8528d02a62f942d99e8ed2c1132b48b5d23963855fe4e8d7ec3"),
    "replay": ("diagnose_single_model_replay.py", "14c54fc63f1ef7c53e18f704efc12d75a9e2a61f26b0fee09d82318a8a4bdad0"),
}
LIVE_SHA = "16248539729bfffd03a4f597d2aebecc2b6a92bb13f2169b857a314c2daa09e4"
MODEL_ID = "B2_ORTH_k5_trial1_seed20261106"
COMMON = ("code-root", "prediction-code-root", "linear-code-root", "predictions", "repository", "source-config",
    "source-weight", "source-head", "source-head-sha256", "target-root", "live-verification",
    "shared-forward-root", "shared-forward-evidence", "score-report", "score-audit", "out")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def error(exc):
    return dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=10))


def load(path, name, expected, register=False):
    path = Path(path).resolve()
    require(sha(path) == expected, "Author source SHA256 differs: " + str(path))
    if name in sys.modules:
        module = sys.modules[name]
        require(Path(module.__file__).resolve() == path, "Conflicting author module: " + name)
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if register and sys.modules.get(name) is module:
            del sys.modules[name]
        raise
    return module


class FixedConstructor:
    def __init__(self, source_class, installer):
        self.source_class, self.installer = source_class, installer
        self.original = self.state = None
        self.before = self.after_forward = self.after_remove = None
        self.events, self.cleanup_errors = [], []
        self.source_count = self.install_count = 0
        self.restored, self.base_exit_code = False, None

    def __enter__(self):
        require(self.original is None, "Constructor context already entered")
        self.original = self.source_class.__init__
        original, owner = self.original, self
        @wraps(original)
        def initialize(source, *args, **kwargs):
            original(source, *args, **kwargs)
            owner.source_count += 1
            owner.events.append(dict(event="original_source_init_returned", source_count=owner.source_count))
            require(owner.source_count == 1, "Exactly one source is allowed in a probe process")
            owner.state = owner.installer()
            owner.install_count += 1
            owner.before = owner.state.metadata()
            require(owner.before["installed"] is True and owner.before["calls"] == 0
                    and owner.before["poisoned"] is False and not owner.before["failures"],
                    "Runtime did not install cleanly before the first source forward")
            owner.events.append(dict(event="fixed_runtime_installed_before_first_forward", install_count=owner.install_count))
        self.source_class.__init__ = initialize
        self.events.append(dict(event="constructor_patch_installed"))
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.state is not None:
                try:
                    self.after_forward = self.state.metadata()
                except BaseException as caught:
                    self.cleanup_errors.append(dict(stage="metadata_before_remove", **error(caught)))
                finally:
                    try:
                        self.state.remove()
                        self.events.append(dict(event="fixed_runtime_removed"))
                    except BaseException as caught:
                        self.cleanup_errors.append(dict(stage="runtime_remove", **error(caught)))
                    finally:
                        try:
                            self.after_remove = self.state.metadata()
                        except BaseException as caught:
                            self.cleanup_errors.append(dict(stage="metadata_after_remove", **error(caught)))
        finally:
            self.source_class.__init__ = self.original
            self.restored = self.source_class.__init__ is self.original
            self.events.append(dict(event="constructor_patch_restored", restored=self.restored))
        return False  # Unknown-key/forward exceptions must propagate as execution failures.


def call_base(base, args, output, report, scope):
    with scope:
        scope.base_exit_code = base.run(args, output, report)
        require(type(scope.base_exit_code) is int and scope.base_exit_code in (0, 1, 2), "Unexpected base return code")
        require(scope.source_count == scope.install_count == 1, "Probe must install exactly once")
    require(scope.restored and not scope.cleanup_errors, "Runtime cleanup failed: " + str(scope.cleanup_errors))
    after, removed = scope.after_forward, scope.after_remove
    require(after is not None and after["installed"] is True and after["calls"] > 0
            and after["poisoned"] is False and not after["failures"], "Runtime failed/poisoned or no sparse calls executed")
    require(removed is not None and removed["installed"] is False and removed["calls"] == after["calls"]
            and removed["poisoned"] is False and not removed["failures"], "Runtime did not cleanly restore installed operations")
    return scope.base_exit_code


def metadata_binding(scope, runtime_hash, policy_hash):
    for name, state in (("before", scope.before), ("after_forward", scope.after_forward), ("after_remove", scope.after_remove)):
        if state is None:
            continue
        require(state["state_sha256"] == digest({k: v for k, v in state.items() if k != "state_sha256"}),
                "Runtime state canonical hash differs: " + name)
        identity = state["identity"]
        require(state["identity_sha256"] == digest(identity)
                and identity["runtime_source_sha256"] == runtime_hash and identity["policy_sha256"] == policy_hash,
                "Runtime/policy metadata binding differs: " + name)
        require(identity["synthetic_cpu_backend"] is False, "Production cannot use a synthetic runtime backend")
    if scope.before is not None and scope.after_remove is not None:
        require(scope.before["identity_sha256"] == scope.after_remove["identity_sha256"], "Runtime identity changed during probe")


def run(args):
    base_name, base_hash = BASES[args.mode]
    base_path = Path(args.base_code_root).resolve() / base_name
    runtime_path = Path(args.runtime_code_root).resolve() / "fixed_spconv_runtime.py"
    policy_path = Path(args.policy).resolve()
    live_path = Path(args.code_root).resolve() / "live_model.py"
    base = load(base_path, "_fixed_probe_" + args.mode, base_hash)
    runtime = load(runtime_path, "_fixed_probe_runtime", args.expected_runtime_sha256)
    policy_bytes_hash = sha(policy_path)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_hash = digest({k: v for k, v in policy.items() if k != "policy_sha256"})
    require(policy["policy_sha256"] == policy_hash and
            (args.expected_policy_sha256 is None or policy_hash == args.expected_policy_sha256), "Policy SHA256 differs")
    output = Path(args.out).resolve()
    require(not output.exists() and not Path(args.out).is_symlink(), "Use a new output directory for each fresh process")
    for name in ("base_code_root", "runtime_code_root", "code_root", "prediction_code_root", "linear_code_root",
                 "predictions", "target_root", "shared_forward_root"):
        root = Path(getattr(args, name)).resolve()
        require(root != output and root not in output.parents, "Output must be outside input/code roots")
    output.mkdir(parents=True, exist_ok=False)
    forwarded = {name.replace("-", "_"): getattr(args, name.replace("-", "_")) for name in COMMON}
    forwarded["self_test"] = False
    if args.mode == "prefix":
        forwarded.update(prefix=args.prefix, registry=args.registry)
        report = dict(schema="cross_domain_source_prefix_probe_v1", prefix=args.prefix, status="running", complete=False,
                      query_gt_loaded=False, probe_source_sha256=base_hash)
        report_path, save = output / "prefix_probe.json", base.save_report
    else:
        forwarded.update(model_id=args.model_id, repeat_source=args.repeat_source, warmup=args.warmup,
                         memory_fraction=args.memory_fraction, save_predictions=args.save_predictions)
        report = dict(schema="cross_domain_single_model_replay_diagnostic_v1", status="running", complete=False,
            outcome=None, query_gt_loaded=False, formal_artifacts_modified=False, completed_fragments=0,
            diagnostic_source_sha256=base_hash)
        report_path, save = output / "diagnostic.json", base.atomic_json
    forwarded = argparse.Namespace(**forwarded)
    report["arguments"] = vars(forwarded)
    report["execution_version_notice"] = "Fixed spconv runtime is a new numerical version; historical differences retained, not a fixed-policy acceptance test."
    binding = dict(wrapper_source_sha256=sha(__file__), base_module=dict(path=str(base_path), sha256=base_hash),
        runtime_module=dict(path=str(runtime_path), sha256=args.expected_runtime_sha256),
        policy=dict(path=str(policy_path), file_sha256=policy_bytes_hash, canonical_sha256=policy_hash),
        live_module=dict(path=str(live_path), sha256=LIVE_SHA))
    scope, code, runtime_error = None, 1, None
    started = time.perf_counter()
    save(report_path, report)
    try:
        # This exact module is reused by base.run -> pred.old_code (origin checked).
        # Importing it does not construct a source or import Pointcept/CUDA kernels.
        live = load(live_path, "live_model", LIVE_SHA, register=True)
        scope = FixedConstructor(live.FrozenSource, lambda: runtime.install(policy, expected_policy_sha256=policy_hash))
        code = call_base(base, forwarded, output, report, scope)
    except BaseException as caught:
        runtime_error = error(caught)
        report.update(status="failed", outcome="execution_error", complete=False, error=runtime_error)
        code = 1
    finally:
        try:
            if scope is not None:
                metadata_binding(scope, args.expected_runtime_sha256, policy_hash)
            require(sha(runtime_path) == args.expected_runtime_sha256 and sha(base_path) == base_hash
                    and sha(live_path) == LIVE_SHA and sha(policy_path) == policy_bytes_hash
                    and sha(__file__) == binding["wrapper_source_sha256"], "Runtime/policy/base files changed during probe")
        except BaseException as caught:
            runtime_error = error(caught)
            report.update(status="failed", outcome="execution_error", complete=False, error=runtime_error)
            code = 1
    base_code = None if scope is None else scope.base_exit_code
    report.update(exit_code=code, elapsed_seconds=time.perf_counter() - started)
    save(report_path, report)
    combined = deepcopy(report)
    combined.pop("report_sha256", None)
    combined.update(schema="cross_domain_fixed_runtime_source_probe_v1", mode=args.mode,
        execution_variant=runtime.RUNTIME_VERSION, base_report_schema=report["schema"],
        base_report_file=report_path.name, base_report_file_sha256=sha(report_path), base_report_sha256=report["report_sha256"],
        base_exit_code=base_code, exit_code=code, binding=binding,
        runtime_state_before=None if scope is None else scope.before,
        runtime_state_after_forward=None if scope is None else scope.after_forward,
        runtime_state_after_remove=None if scope is None else scope.after_remove,
        cleanup=dict(constructor_restored=scope is None or scope.restored, install_count=0 if scope is None else scope.install_count,
                     errors=[] if scope is None else scope.cleanup_errors),
        runtime_events=[] if scope is None else scope.events, runtime_error=runtime_error,
        fixed_policy_cross_process_validated=False, historical_exactness_is_policy_acceptance=False,
        numerical_scope=["This is a new numerical execution version; old historical equality or inequality is reported unchanged.",
            "rc2 is completed diagnosis with differences, never proof of fixed-policy reproducibility.",
            "Two separate fresh prefix runs then two separate fresh whole-scene replay runs must be compared externally.",
            "No infer_fragment wrapper: prefix saves its original feature4096 arrays; replay saves rawpred when --save-predictions is passed.",
            "Unknown keys and runtime failures propagate; no fallback algorithm or masked exception."])
    save(output / "fixed_runtime_probe.json", combined)
    print(json.dumps(dict(status=combined["status"], outcome=combined.get("outcome"), exit_code=code,
        base_exit_code=base_code, execution_variant=runtime.RUNTIME_VERSION, out=str(output),
        policy_sha256=policy_hash, report_sha256=combined["report_sha256"], cross_process_validated=False)), flush=True)
    return code


def self_test():
    class Source:
        def __init__(self, fail=False):
            if fail:
                raise RuntimeError("fake init failed")
            self.initialized = True
    class State:
        def __init__(self, cleanup_fail=False):
            self.installed, self.poisoned, self.calls, self.failures = True, False, 0, []
            self.cleanup_fail = cleanup_fail
        def metadata(self):
            return dict(installed=self.installed, poisoned=self.poisoned, calls=self.calls, failures=list(self.failures))
        def remove(self):
            self.installed = False
            if self.cleanup_fail:
                raise RuntimeError("fake remove failure")
    original, checks = Source.__init__, []
    for scenario in ("exact", "historical_different", "constructor", "install", "unknown_key", "cleanup"):
        created = []
        def installer():
            if scenario == "install":
                raise RuntimeError("fake install failed before mutation")
            state = State(cleanup_fail=scenario == "cleanup")
            created.append(state)
            return state
        scope = FixedConstructor(Source, installer)
        def base_run(args, out, report):
            source = Source(fail=scenario == "constructor")
            require(source.initialized and scope.before["calls"] == 0, "Installed before constructor returned")
            state = created[0]
            if scenario == "unknown_key":
                state.poisoned = True
                state.failures.append("unknown policy key")
                raise RuntimeError("unknown policy key; must propagate")
            state.calls = 2
            return 0 if scenario == "exact" else 2
        try:
            result = call_base(SimpleNamespace(run=base_run), None, None, {}, scope)
        except (ValueError, RuntimeError):
            require(scenario in ("constructor", "install", "unknown_key", "cleanup"), "Unexpected failure")
        else:
            require(scenario in ("exact", "historical_different") and result == (0 if scenario == "exact" else 2),
                    "Scientific return code changed or failure swallowed")
        require(scope.restored and Source.__init__ is original and all(not s.installed for s in created), "Patch/runtime leaked")
        checks.append(scenario + "_cleanup_and_return_code")
    return dict(passed=True, checks=checks, stdlib_cpu_fakes_only=True, cuda_called=False, real_probe_executed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-code-root", "policy", "base-code-root", "expected-runtime-sha256", "expected-policy-sha256") + COMMON:
        parser.add_argument("--" + name)
    parser.add_argument("--mode", choices=("prefix", "replay"))
    parser.add_argument("--prefix", choices=("formal", "diagnostic"))
    parser.add_argument("--registry")
    parser.add_argument("--model-id", choices=(MODEL_ID,), default=MODEL_ID)
    parser.add_argument("--repeat-source", choices=("first", "all"), default="first")
    parser.add_argument("--warmup", choices=("none", "cost"), default="none")
    parser.add_argument("--memory-fraction", type=float, choices=(.35, .85), default=.85)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    required = ("runtime-code-root", "policy", "base-code-root", "expected-runtime-sha256", "mode") + COMMON
    if args.mode == "prefix":
        required += ("prefix", "registry")
    missing = ["--" + n for n in required if not getattr(args, n.replace("-", "_"))]
    if missing:
        parser.error("required: " + ", ".join(missing))
    if args.mode == "replay" and (args.prefix is not None or args.registry is not None):
        parser.error("--prefix/--registry belong to prefix mode; replay binds its original manifest registry")
    try:
        return run(args)
    except BaseException as caught:
        print(json.dumps(dict(status="failed", outcome="execution_error", exit_code=1,
                              error=dict(type=type(caught).__name__, message=str(caught)))), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
