"""Single-descriptor spconv 2.3.6 forward runtime; never edits installed files.

Import is CPU/CUDA-free. install(policy)->state; state.metadata(); state.remove().
Policy schema spconv_fixed_algorithm_policy_v1:
 {observer_source_sha256, observer_report_sha256, entries:[
   {policy_key:{family,dtypes:[di,dw,do],K,C,arch:[major,minor],op:'forward'},
    descriptor_repr,splitk:1,query_arguments:[...]}], policy_sha256}
policy_sha256 hashes canonical JSON excluding itself. Entries must be chosen
from actual observer evidence, never query scores. Unrecognized fields fail.

A fresh single-descriptor C++ tuner may profile that ONE descriptor to populate
its own cache. There is no free choice among descriptors, no fallback and no
unknown-key tuning. Genuine CUDA reproducibility still requires separate tests.
"""
from __future__ import annotations

from copy import deepcopy
import functools
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

RUNTIME_VERSION = "spconv_fixed_single_descriptor_v1"
POLICY_SCHEMA = "spconv_fixed_algorithm_policy_v1"
KEY_FIELDS = frozenset(("family", "dtypes", "K", "C", "arch", "op"))
ALIASES = ("GEMM", "CONV", "GEMM_CPP", "CONV_CPP")
INSTALL_LOCK = threading.Lock()


class RuntimeBoundaryError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise RuntimeBoundaryError(message)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plain(value):
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "value"):
        return plain(value.value)
    raise RuntimeBoundaryError("Unexpected non-JSON policy/query field")


def _validate_policy(policy, expected_hash=None):
    require(isinstance(policy, dict), "policy must be a JSON object")
    require(set(policy) == {"schema", "observer_source_sha256", "observer_report_sha256", "entries", "policy_sha256"},
            "Unrecognized/missing policy fields")
    require(policy["schema"] == POLICY_SCHEMA, "Wrong policy schema")
    for key in ("observer_source_sha256", "observer_report_sha256", "policy_sha256"):
        value = policy[key]
        require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "Invalid policy SHA256")
    token = canonical_hash({k: v for k, v in policy.items() if k != "policy_sha256"})
    require(token == policy["policy_sha256"] and (expected_hash is None or token == expected_hash), "Policy hash differs")
    require(isinstance(policy["entries"], list) and bool(policy["entries"]), "Empty descriptor policy")
    indexed = {}
    for entry in policy["entries"]:
        require(isinstance(entry, dict) and set(entry) == {"policy_key", "descriptor_repr", "splitk", "query_arguments"},
                "Unrecognized/missing policy entry fields")
        key = entry["policy_key"]
        require(isinstance(key, dict) and set(key) == KEY_FIELDS and key["family"] in ("native", "implicit")
                and key["op"] == "forward", "Invalid policy key")
        require(type(key["K"]) is int and key["K"] > 0 and type(key["C"]) is int and key["C"] > 0, "Invalid K/C")
        require(type(key["dtypes"]) is list and len(key["dtypes"]) == 3
                and all(type(x) is int and x >= 0 for x in key["dtypes"]), "Invalid tensorview dtype key")
        require(type(key["arch"]) is list and len(key["arch"]) == 2
                and all(type(x) is int and x >= 0 for x in key["arch"]), "Invalid arch key")
        require(type(entry["splitk"]) is int and entry["splitk"] == 1, "Only splitk=1 forward is permitted")
        require(isinstance(entry["descriptor_repr"], str) and bool(entry["descriptor_repr"]), "Missing descriptor repr")
        require(isinstance(entry["query_arguments"], list) and len(entry["query_arguments"]) ==
                (15 if key["family"] == "native" else 9), "Wrong observed query signature")
        token = canonical_hash(key)
        require(token not in indexed, "Duplicate/ambiguous policy key")
        indexed[token] = deepcopy(entry)
    return indexed


def build_policy_from_observation(path):
    """Return JSON policy from the completed signed observer report; never write.

    First occurrence per key wins only if EVERY later occurrence agrees exactly
    on descriptor/splitk/arch. Scores/outcome are never an algorithm criterion.
    """
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    require(report.get("schema") == "cross_domain_observed_source_prefix_v1"
        and report.get("complete") is True and report.get("status") == "diagnosed"
        and report.get("query_gt_loaded") is False and report.get("source_verified_after") is True,
        "Need a completed actual observation report")
    require(report.get("report_sha256") == canonical_hash({k: v for k, v in report.items() if k != "report_sha256"}),
            "Observation self-hash differs")
    require(report.get("constructor_restored") is True and not report.get("cleanup_errors")
            and not report.get("instrumentation_error"), "Observer instrumentation did not cleanly finish")
    observation = report["observer_report"]
    require(observation["schema"] == "spconv_readonly_algorithm_observation_v1"
        and observation["attached"] is False and not observation["errors"]
        and observation["runtime"]["synthetic_cpu_backend"] is False,
        "Need detached actual CUDA observer evidence")
    records = observation["records"]
    require(bool(records) and len(records) == observation["observed_calls"] == observation["completed_calls"]
        and [r["call_index"] for r in records] == list(range(len(records))), "Observation coverage/order differs")
    entries, arches = {}, set()
    for record in records:
        require(record["observation_status"] == "recorded" and not record.get("pre_error") and not record.get("post_error"),
                "Partial/error observation cannot select an algorithm")
        conf, tuner = record["configuration"], record["tuner"]
        require(conf["training"] is False and conf["subm"] is True and conf["inverse"] is False
            and conf["weight_dtype"] == "torch.float32" and record["input"]["features"]["dtype"] == "torch.float32"
            and record["output"]["features"]["dtype"] == "torch.float32"
            and record["input"]["features"]["device"] == record["output"]["features"]["device"] == "cuda:0",
            "Only actual frozen float32 CUDA SubM observations are supported")
        require(tuner["status"] == "hit" and tuner["read_only_cache_lookup"] is True and tuner["tune_called"] is False
            and tuner["cpp_gemm_enabled"] is True and tuner["splitk"] == 1,
            "Every observation must be a single-split forward cache hit")
        key = tuner["policy_key"]
        require(conf["K"] == key["K"] and conf["C"] == key["C"] and key["arch"] == tuner["arch"] == tuner["selected_arch"],
                "Observed key/module/architecture mismatch")
        require(key["dtypes"] == [tuner["input_dtype_tv"], tuner["weight_dtype_tv"], tuner["output_dtype_tv"]]
            == [tuner["descriptor"]["dtype_a"], tuner["descriptor"]["dtype_b"], tuner["descriptor"]["dtype_c"]],
            "Observed descriptor dtype mismatch")
        arches.add(tuple(key["arch"]))
        token = canonical_hash(key)
        entry = dict(policy_key=deepcopy(key), descriptor_repr=tuner["descriptor_repr"], splitk=1,
                     query_arguments=deepcopy(tuner["query_arguments"]))
        if token in entries:
            require(entries[token]["descriptor_repr"] == entry["descriptor_repr"], "Same observer key has multiple descriptors")
        else:
            entries[token] = entry
    require(len(arches) == 1, "Observation mixes CUDA architectures")
    policy = dict(schema=POLICY_SCHEMA, observer_source_sha256=observation["observer_source_sha256"],
                  observer_report_sha256=report["report_sha256"], entries=list(entries.values()))
    policy["policy_sha256"] = canonical_hash(policy)
    _validate_policy(policy)
    return policy


def _backend():
    """Imports only the actual installed library; called explicitly at install()."""
    import torch
    import spconv
    import cumm
    from spconv.pytorch import ops
    from spconv import algo, core, algocore, constants
    from spconv.pytorch.cppcore import _TORCH_DTYPE_TO_TV
    from cumm.conv.bases import ConvOpType
    from cumm.gemm.algospec.core import ShuffleStrideType
    from cumm import tensorview as tv
    require(str(spconv.__version__) == "2.3.6", "Only audited spconv 2.3.6 is supported")
    modules = ("spconv", "spconv.algo", "spconv.algocore", "spconv.core", "spconv.constants",
               "spconv.pytorch.ops", "spconv.pytorch.cppcore", "cumm", "cumm.conv.bases", "cumm.gemm.algospec.core")
    files = {}
    for name in modules:
        module = sys.modules.get(name)
        path = getattr(module, "__file__", None)
        require(isinstance(path, str) and Path(path).is_file(), "Missing installed module provenance: " + name)
        files[name] = dict(path=str(Path(path).resolve()), sha256=file_hash(path))
    return SimpleNamespace(torch=torch, ops=ops, constants=constants, synthetic=False,
        dtype_map=_TORCH_DTYPE_TO_TV, native=int(core.ConvAlgo.Native.value),
        conv_forward=int(ConvOpType.kForward.value), forward_hint=int(core.AlgoHint.Fowrard.value),
        shuffle_ac=int(ShuffleStrideType.ShuffleAC.value), no_activation=plain(tv.gemm.Activation.None_),
        arch=lambda tensor: tuple(torch.cuda.get_device_capability(tensor.device)),
        pools=dict(native=[algocore.get_gemm_algo_desp_from_param(p) for p in core.ALL_NATIVE_PARAMS],
                   implicit=[algocore.get_conv_algo_desp_from_param(p) for p in core.ALL_IMPGEMM_PARAMS]),
        factories=dict(native=algo.GemmTunerSimple, implicit=algo.ConvTunerSimple),
        provenance=dict(torch=str(torch.__version__), cuda=torch.version.cuda, spconv=str(spconv.__version__),
                        cumm=str(getattr(cumm, "__version__", "unavailable")), modules=files))


def _flags(b):
    return dict(cpp_gemm=bool(b.ops.SPCONV_CPP_GEMM), krsc=bool(b.constants.ALL_WEIGHT_IS_KRSC),
        spconv_tf32=bool(b.constants.SPCONV_ALLOW_TF32),
        matmul_tf32=bool(b.torch.backends.cuda.matmul.allow_tf32), cudnn_tf32=bool(b.torch.backends.cudnn.allow_tf32))


def _native_profile(counts, capacity, kernel_volume):
    require(len(counts) == kernel_volume and all(type(x) is int and x >= 0 for x in counts), "Invalid Native pair counts")
    counts = [min(x, capacity) if x != 0 else 0 for x in counts]
    if all(x == 0 for x in counts):
        return dict(center_only=True, profile_index=None, nhot=0)
    index = kernel_volume // 2 - 1  # frozen source uses submanifold forward only
    require(index >= 0, "Unsupported Native kernel")
    if counts[index] == 0:
        index = max(range(len(counts)), key=lambda i: counts[i])
    require(counts[index] > 0, "Native forward has no positive profile")
    return dict(center_only=False, profile_index=index, nhot=counts[index])


def _check_observed_query(entry, b):
    key, q = entry["policy_key"], entry["query_arguments"]
    if key["family"] == "implicit":
        require(q == [b.conv_forward, *key["dtypes"], key["K"], key["C"], key["arch"], -1, False],
                "Observed implicit cache query does not match key")
    else:
        require(q[:3] == key["dtypes"] and q[4] == [key["K"], key["C"]]
            and q[6:11] == [False, True, False, key["arch"], b.shuffle_ac] and q[12] == []
            and q[14] == b.forward_hint and q[11] == q[13] and len(q[11]) == 1 and q[11][0] > 0,
            "Observed Native cache query is not the audited KRSC ShuffleAC forward")
        require(len(q[3]) == len(q[5]) == 2 and q[3][1] == key["C"] and q[5][1] == key["K"],
                "Observed Native feature/output shapes disagree with key")


class RuntimeState:
    def __init__(self, policy, b, entries):
        self._b, self._policy, self._entries = b, deepcopy(policy), entries
        self._owner_thread, self._lock = threading.get_ident(), threading.Lock()
        self._original_functions = {"native": b.ops.indice_conv, "implicit": b.ops.implicit_gemm}
        self._signatures = {family: inspect.signature(fn) for family, fn in self._original_functions.items()}
        self._original_aliases = {name: getattr(b.ops, name) for name in ALIASES}
        self._tuners, self._descriptors, self._wrappers = {}, {}, {}
        self._installed, self._poisoned = False, False
        self._calls, self._failures, self._center_only = 0, [], 0
        self._per_key, self._last_queries = {}, {}
        self._initial_flags = _flags(b)
        require(self._initial_flags["cpp_gemm"] and self._initial_flags["krsc"], "Requires C++ ops and KRSC weights")
        required = {"native": {"features", "filters", "indice_pairs", "indice_pair_num", "num_activate_out", "inverse", "subm", "algo"},
                    "implicit": {"features", "filters", "pair_fwd", "pair_mask_fwd_splits", "mask_argsort_fwd_splits",
                        "num_activate_out", "masks", "is_train", "is_subm", "fp32_accum", "output_dtype"}}
        for family, signature in self._signatures.items():
            require(required[family].issubset(signature.parameters), "Installed ops signature differs: " + family)
            require(not any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.parameters.values()),
                    "Variadic ops signature is not auditable")
        for token, entry in entries.items():
            _check_observed_query(entry, b)
            family = entry["policy_key"]["family"]
            matches = [d for d in b.pools[family] if repr(d) == entry["descriptor_repr"]]
            require(len(matches) == 1, "Descriptor must uniquely match ACTUAL constructor pool")
            require(hasattr(matches[0], "copy"), "Descriptor copy API is unavailable")
            descriptor = matches[0].copy()
            require(repr(descriptor) == entry["descriptor_repr"], "Descriptor copy changed identity")
            require([int(descriptor.dtype_a), int(descriptor.dtype_b), int(descriptor.dtype_c)] == entry["policy_key"]["dtypes"],
                    "Descriptor dtype identity differs")
            require(not bool(descriptor.split_k_parallel), "Parallel split-K is outside this forward runtime")
            if family == "native":
                require(bool(descriptor.trans_a) is False and bool(descriptor.trans_b) is True
                    and bool(descriptor.trans_c) is False and int(descriptor.shuffle_type) == b.shuffle_ac,
                    "Native descriptor transpose/shuffle contract differs")
            else:
                require(int(descriptor.op_type) == b.conv_forward and int(descriptor.ndim) == 3
                    and not bool(descriptor.dynamic_mask) and not bool(descriptor.is_int8_inference),
                    "Unsupported implicit descriptor")
            self._descriptors[token] = descriptor
            # This is an independent single-element constructor, not a modified global prebuilt pool.
            self._tuners[token] = b.factories[family]([descriptor])
            self._per_key[token] = dict(policy_key=entry["policy_key"], calls=0, cache_verified_calls=0,
                                       center_only_calls=0, descriptor_repr=entry["descriptor_repr"], constructor_candidates=1)
        self._identity = dict(execution_variant=RUNTIME_VERSION, policy_sha256=policy["policy_sha256"],
            observer_source_sha256=policy["observer_source_sha256"], observer_report_sha256=policy["observer_report_sha256"],
            runtime_source_sha256=file_hash(__file__), installed_library=b.provenance,
            synthetic_cpu_backend=bool(b.synthetic), flags=self._initial_flags,
            ops_signatures={family: list(sig.parameters) for family, sig in self._signatures.items()},
            pool_provenance="core.ALL_NATIVE_PARAMS/ALL_IMPGEMM_PARAMS converted by algocore; never prebuilt pools",
            policy_keys=[entry["policy_key"] for entry in entries.values()],
            no_unknown_key_tuning=True, single_descriptor_profiling_may_occur=True, forward_only=True)
        self._identity_sha256 = canonical_hash(self._identity)

    def _describe_call(self, family, args, kwargs):
        b, torch = self._b, self._b.torch
        bound = self._signatures[family].bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        known = {"native": {"features", "filters", "indice_pairs", "indice_pair_num", "num_activate_out", "inverse", "subm",
                             "algo", "timer", "bias", "act_alpha", "act_beta", "act_type"},
                 "implicit": {"features", "filters", "pair_fwd", "pair_mask_fwd_splits", "mask_argsort_fwd_splits", "num_activate_out",
                    "masks", "is_train", "is_subm", "timer", "fp32_accum", "bias", "act_alpha", "act_beta", "act_type",
                    "output_scale", "scale", "output_add", "output_add_scale", "output_dtype"}}
        require(set(a) <= known[family], "Unrecognized actual ops parameters")
        require(not torch.is_grad_enabled(), "Fixed runtime is inference/forward-only; use no_grad or inference_mode")
        f, w = a["features"], a["filters"]
        require(isinstance(f, torch.Tensor) and isinstance(w, torch.Tensor)
            and f.dtype == w.dtype == torch.float32 and f.device == w.device
            and f.ndim == 2 and w.ndim == 5 and f.is_contiguous() and w.is_contiguous()
            and not f.requires_grad and not w.requires_grad, "Only frozen contiguous float32 3D KRSC inputs are supported")
        if not b.synthetic:
            require(f.device == torch.device("cuda:0") and __import__("os").environ.get("CUDA_VISIBLE_DEVICES") == "7", "Only selected GPU7/cuda:0")
        k, c = int(w.shape[0]), int(w.shape[-1])
        require(c == f.shape[1] and type(a["num_activate_out"]) is int and a["num_activate_out"] == len(f) > 0,
                "SubM output/input count or channels changed")
        require(a.get("act_alpha", 0.) == 0. and a.get("act_beta", 0.) == 0.
            and plain(a.get("act_type", b.no_activation)) == b.no_activation, "Fused activation is outside audited source")
        bias = a.get("bias")
        if bias is not None:
            require(family == "implicit" and isinstance(bias, torch.Tensor)
                and bias.dtype == f.dtype and bias.device == f.device and tuple(bias.shape) == (k,)
                and bias.is_contiguous() and not bias.requires_grad,
                "Only the source's frozen float32 implicit-convolution bias is supported")
        profile = None
        if family == "native":
            require(a["inverse"] is False and a["subm"] is True and plain(a["algo"]) == b.native, "Native non-forward/non-subm path rejected")
            require(math.prod(w.shape[1:-1]) == 125, "Only registered 5x5x5 Native stem is supported")
            pairs, counts = a["indice_pairs"], a["indice_pair_num"]
            require(isinstance(pairs, torch.Tensor) and pairs.ndim == 3 and pairs.shape[0] == 2 and pairs.shape[1] == 125
                and isinstance(counts, torch.Tensor) and counts.ndim == 1 and counts.numel() == 125,
                "Native pair metadata shape differs")
            profile = _native_profile(counts.detach().cpu().tolist(), int(pairs.shape[2]), 125)
        else:
            require(a["is_train"] is False and a["is_subm"] is True and math.prod(w.shape[1:-1]) == 27,
                    "Only eval 3x3x3 implicit SubM forward is supported")
            require(a["fp32_accum"] is None and a.get("output_dtype") in (None, torch.float32)
                and a.get("output_scale", 1.) == 1. and a.get("scale") is None and a.get("output_add") is None
                and a.get("output_add_scale", 0.) == 0., "Implicit output/accumulation/fusion options changed")
            pair = a["pair_fwd"]
            require(isinstance(pair, torch.Tensor) and pair.ndim == 2 and tuple(pair.shape) == (27, len(f)), "Implicit pair shape differs")
        key = dict(family=family, dtypes=[int(b.dtype_map[f.dtype]), int(b.dtype_map[w.dtype]), int(b.dtype_map[f.dtype])],
                   K=k, C=c, arch=list(b.arch(f)), op="forward")
        token = canonical_hash(key)
        require(token in self._entries and self._entries[token]["policy_key"] == key, "Unknown actual policy key; original op was NOT called")
        return a, key, token, profile

    def _lookup(self, family, a, key, profile, output, tuner):
        b, torch = self._b, self._b.torch
        require(isinstance(output, torch.Tensor) and output.dtype == torch.float32
            and output.device == a["features"].device and tuple(output.shape) == (a["num_activate_out"], key["K"]),
            "Actual output dtype/shape/device differs")
        require(int(b.dtype_map[output.dtype]) == key["dtypes"][2], "Actual output tensorview dtype differs")
        if family == "native":
            if profile["center_only"]:
                return None
            q = (*key["dtypes"], list(a["features"].shape), [key["K"], key["C"]], list(output.shape), False, True, False,
                 tuple(key["arch"]), b.shuffle_ac, [profile["nhot"]], [], [profile["nhot"]], b.forward_hint)
        else:
            q = (b.conv_forward, *key["dtypes"], key["K"], key["C"], tuple(key["arch"]), -1, False)
        selected, exists = tuner.get_tuned_algo(*q)
        require(exists, "Singleton tuner has no actual forward cache result; no fallback")
        require(repr(selected.algo_desp) == self._entries[canonical_hash(key)]["descriptor_repr"]
            and int(selected.splitk) == 1 and list(selected.arch) == key["arch"], "Actual cached algorithm/arch/splitk violates policy")
        return plain(q)

    def _call(self, family, args, kwargs):
        require(threading.get_ident() == self._owner_thread, "Runtime ops cannot execute concurrently/on another thread")
        require(self._lock.acquire(blocking=False), "Reentrant/concurrent sparse-op invocation rejected")
        swapped, alias, original_alias = False, None, None
        try:
            require(self._installed and not self._poisoned, "Runtime removed or failed; reinstall explicitly after a failure")
            require(_flags(self._b) == self._initial_flags, "Numeric/runtime flags changed after install")
            require(all(getattr(self._b.ops, name) is value for name, value in self._original_aliases.items()), "External tuner alias mutation")
            require(self._b.ops.indice_conv is self._wrappers["native"] and self._b.ops.implicit_gemm is self._wrappers["implicit"],
                    "Installed ops wrapper ownership changed")
            a, key, token, profile = self._describe_call(family, args, kwargs)
            tuner = self._tuners[token]
            alias = "GEMM_CPP" if family == "native" else "CONV_CPP"
            original_alias = self._original_aliases[alias]
            # Center-only Native goes through its original torch.mm bypass; no cache lookup is required.
            center_only = family == "native" and profile["center_only"]
            if not center_only:
                setattr(self._b.ops, alias, tuner)
                swapped = True
            result = self._original_functions[family](*args, **kwargs)
            if family == "implicit":
                require(isinstance(result, tuple) and len(result) == 3, "Implicit op must return its exact 3-tuple contract")
                output = result[0]
            else:
                output = result
            query = self._lookup(family, a, key, profile, output, tuner)
            self._calls += 1
            counts = self._per_key[token]
            counts["calls"] += 1
            if center_only:
                self._center_only += 1
                counts["center_only_calls"] += 1
            else:
                counts["cache_verified_calls"] += 1
            self._last_queries[token] = dict(query_arguments=query, native_profile=profile,
                verified_descriptor=None if center_only else self._entries[token]["descriptor_repr"],
                splitk=None if center_only else 1, center_only=center_only)
            return result  # Native Tensor / implicit (Tensor, mask-or-None, width) object unchanged.
        except BaseException as exc:
            self._poisoned = True
            self._failures.append(dict(family=family, error_type=type(exc).__name__, error=str(exc)))
            raise
        finally:
            if swapped:
                changed = getattr(self._b.ops, alias) is not tuner
                setattr(self._b.ops, alias, original_alias)
                if changed:
                    self._poisoned = True
                    self._failures.append(dict(family=family, error_type="AliasChangedDuringCall", error=alias))
                    self._lock.release()
                    raise RuntimeBoundaryError("Tuner alias changed during original op; restored but result rejected")
            self._lock.release()

    def metadata(self):
        result = dict(schema="spconv_fixed_algorithm_runtime_state_v1", identity=deepcopy(self._identity),
            identity_sha256=self._identity_sha256, installed=self._installed, poisoned=self._poisoned,
            calls=self._calls, center_only_calls=self._center_only,
            per_key=deepcopy(list(self._per_key.values())), last_queries=deepcopy(self._last_queries), failures=deepcopy(self._failures),
            limitations=["Singleton descriptor cache may use internal profiling; uniqueness removes algorithm-selection alternatives, not every kernel source of numerical variation.",
                "Requires actual two-fresh-process, whole-scene and multi-scene exact tests before production use.",
                "This is a new numerical execution version; previous source/live gate does not certify it."])
        result["state_sha256"] = canonical_hash(result)
        return result

    def remove(self):
        require(threading.get_ident() == self._owner_thread, "Remove runtime from its installation thread")
        require(self._lock.acquire(blocking=False), "Cannot remove during an active sparse op")
        try:
            if not self._installed:
                return self.metadata()
            ops = self._b.ops
            require(ops.indice_conv is self._wrappers["native"] and ops.implicit_gemm is self._wrappers["implicit"],
                    "Refuse to overwrite someone else's ops wrapper")
            require(all(getattr(ops, name) is value for name, value in self._original_aliases.items()), "Tuner aliases not restored")
            ops.indice_conv, ops.implicit_gemm = self._original_functions["native"], self._original_functions["implicit"]
            self._installed = False
            return self.metadata()
        finally:
            self._lock.release()

    def __enter__(self):
        require(self._installed, "Runtime is not installed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
        return False


def install(policy, *, expected_policy_sha256=None, _backend_for_test=None):
    """Install once in the calling thread; policy is parsed JSON, not executable code."""
    entries = _validate_policy(policy, expected_policy_sha256)
    require(INSTALL_LOCK.acquire(blocking=False), "Concurrent installation rejected")
    try:
        b = _backend() if _backend_for_test is None else _backend_for_test
        require(not getattr(b.ops.indice_conv, "_fixed_spconv_runtime", False)
            and not getattr(b.ops.implicit_gemm, "_fixed_spconv_runtime", False), "A fixed runtime is already installed")
        state = RuntimeState(policy, b, entries)
        for family, original in state._original_functions.items():
            def wrapper(*args, _family=family, **kwargs):
                return state._call(_family, args, kwargs)
            wrapper = functools.wraps(original)(wrapper)
            wrapper._fixed_spconv_runtime = True
            state._wrappers[family] = wrapper
        b.ops.indice_conv, b.ops.implicit_gemm = state._wrappers["native"], state._wrappers["implicit"]
        state._installed = True
        return state
    finally:
        INSTALL_LOCK.release()


attach = install


def remove(state):
    return state.remove()
