"""Read-only hooks for actual spconv sparse-convolution outputs and tuner caches.

No torch/spconv/cumm import or CUDA call at module import. attach() is intended
for an ALREADY constructed frozen CUDA source in an authorized diagnostic run.
The observer never calls tune_and_cache/get_all_available, changes algorithms,
or writes files. Hashing tensors copies them to CPU and synchronizes; it can
perturb first-call profiling timing, so compare equally instrumented processes.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


DESCRIPTOR_FIELDS = ("algo", "tile_shape", "warp_tile_shape", "num_stage", "dtype_a", "dtype_b", "dtype_c",
    "dacc", "dcomp", "trans_a", "trans_b", "trans_c", "tensorop", "shuffle_type", "element_per_access_a", "element_per_access_b",
    "element_per_access_c", "access_per_vector", "min_arch", "is_nvrtc", "split_k_serial", "split_k_parallel",
    "ndim", "op_type", "iter_algo", "layout_i", "layout_w", "layout_o", "interleave_i", "interleave_w",
    "interleave_o", "mask_sparse", "increment_k_first", "dynamic_mask", "is_int8_inference")
PAIR_FIELDS = ("indices", "out_indices", "indice_pairs", "indice_pair_num", "pair_fwd", "pair_bwd",
               "pair_mask_fwd_splits", "mask_argsort_fwd_splits", "masks")


def plain(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "value"):
        return plain(value.value)
    return str(value)


def backend():
    import torch
    from spconv.pytorch.conv import SparseConvolution
    from spconv.pytorch import ops
    from spconv import constants
    from spconv.pytorch.cppcore import _TORCH_DTYPE_TO_TV
    from spconv.core import ConvAlgo, AlgoHint
    from cumm.conv.bases import ConvOpType
    from cumm.gemm.algospec.core import ShuffleStrideType
    return SimpleNamespace(torch=torch, sparse_type=SparseConvolution, ops=ops, constants=constants,
        dtype_map=_TORCH_DTYPE_TO_TV, native=int(ConvAlgo.Native.value),
        conv_forward=int(ConvOpType.kForward.value), forward_hint=int(AlgoHint.Fowrard.value),
        shuffle_ac=int(ShuffleStrideType.ShuffleAC.value), synthetic=False,
        arch=lambda tensor: tuple(torch.cuda.get_device_capability(tensor.device)))


class SpconvAlgorithmObserver:
    """obs.attach(model); forward(); obs.remove(); report=obs.report().

    Also usable as `with obs.attach(model, tag='first_fragment'):`. Hook returns
    are always None: no input/output replacement. `_backend` is a CPU test seam,
    not a production option. Each call records a current cache lookup separately
    from the selected module.algo family. Cache state is not a parameter/buffer.
    """
    def __init__(self, *, _backend=None):
        self._backend = _backend
        self._handles, self._pending, self._records = [], {}, []
        self._module_calls, self._modules, self._errors = {}, [], []
        self._tag = None

    def _tensor(self, tensor):
        torch = self._backend.torch
        if not isinstance(tensor, torch.Tensor):
            # Indice masks are NumPy uint32 arrays in the actual implementation.
            if hasattr(tensor, "dtype") and hasattr(tensor, "shape") and hasattr(tensor, "tobytes"):
                return dict(dtype=str(tensor.dtype), shape=list(tensor.shape),
                            sha256=hashlib.sha256(tensor.tobytes(order="C")).hexdigest())
            return plain(tensor)
        data = tensor.detach().cpu().contiguous()
        raw = data.reshape(-1).view(torch.uint8).numpy().tobytes()
        return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), stride=list(tensor.stride()),
                    device=str(tensor.device), sha256=hashlib.sha256(raw).hexdigest())

    def _hash_value(self, value):
        if isinstance(value, (tuple, list)):
            return [self._hash_value(v) for v in value]
        return self._tensor(value)

    def _sparse(self, value):
        return dict(features=self._tensor(value.features), indices=self._tensor(value.indices),
            spatial_shape=plain(value.spatial_shape), batch_size=int(value.batch_size))

    def attach(self, model, *, tag=None):
        if self._handles:
            raise RuntimeError("Observer is already attached")
        if self._backend is None:
            self._backend = backend()
        self._tag = tag
        self._modules = []
        try:
            for name, module in model.named_modules():
                if not isinstance(module, self._backend.sparse_type):
                    continue
                description = dict(name=name, class_name=type(module).__module__+"."+type(module).__qualname__,
                    algo=plain(module.algo), algo_repr=str(module.algo), K=int(module.out_channels), C=int(module.in_channels),
                    kernel_size=plain(module.kernel_size), subm=bool(module.subm), inverse=bool(module.inverse),
                    indice_key=plain(module.indice_key), weight_dtype=str(module.weight.dtype),
                    weight_shape=list(module.weight.shape), training=bool(module.training))
                self._modules.append(description)
                self._handles.append(module.register_forward_pre_hook(
                    lambda mod, args, desc=description: self._pre(mod, args, desc)))
                self._handles.append(module.register_forward_hook(
                    lambda mod, args, output, desc=description: self._post(mod, args, output, desc)))
            if not self._handles:
                raise ValueError("No actual spconv SparseConvolution modules found")
        except BaseException:
            self.remove()
            raise
        return self

    def __enter__(self):
        if not self._handles:
            raise RuntimeError("Call attach(model) before entering observer context")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
        return False

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for stack in self._pending.values():
            for record in stack:
                record["observation_status"] = "forward_did_not_complete"
        self._pending.clear()

    def _pre(self, module, args, description):
        name = description["name"]
        self._module_calls[name] = self._module_calls.get(name, 0)+1
        record = dict(call_index=len(self._records), module=name, module_call=self._module_calls[name], tag=self._tag,
                      configuration=deepcopy(description), observation_status="started")
        self._records.append(record)
        self._pending.setdefault(id(module), []).append(record)
        try:
            record["input"] = self._sparse(args[0])
        except Exception as exc:
            record["pre_error"] = type(exc).__name__+": "+str(exc)
        return None

    def _post(self, module, args, output, description):
        stack = self._pending.get(id(module), [])
        if not stack:
            self._errors.append(dict(module=description["name"], error="post_without_pre"))
            return None
        record = stack.pop()
        try:
            source = args[0]
            record["output"] = self._sparse(output)
            record["algo_after"] = plain(module.algo)
            data = getattr(output, "indice_dict", {}).get(module.indice_key)
            if data is None:
                data = getattr(source, "indice_dict", {}).get(module.indice_key)
            record["indice_data"] = None if data is None else {
                k: self._hash_value(getattr(data, k)) for k in PAIR_FIELDS if hasattr(data, k)}
            record["tuner"] = self._lookup(module, source, output, data)
            record["observation_status"] = "recorded" if "pre_error" not in record else "partial"
        except Exception as exc:
            record["post_error"] = type(exc).__name__+": "+str(exc)
            record["observation_status"] = "partial"
        return None

    def _lookup(self, module, source, output, data):
        b = self._backend
        features, weight, result = source.features, module.weight, output.features
        details = dict(read_only_cache_lookup=True, tune_called=False,
            cpp_gemm_enabled=bool(b.ops.SPCONV_CPP_GEMM), spconv_allow_tf32=bool(b.constants.SPCONV_ALLOW_TF32))
        if features.device.type != "cuda" and not b.synthetic:
            return dict(details, status="not_cuda_no_cache_query")
        if not b.ops.SPCONV_CPP_GEMM:
            return dict(details, status="unsupported_python_fallback_no_cpp_query")
        if getattr(module, "conv1x1", False):
            return dict(details, status="torch_mm_bypass_no_tuner")
        arch = tuple(b.arch(features))
        di, dw, do = [int(b.dtype_map[t.dtype]) for t in (features, weight, result)]
        k, c = int(module.out_channels), int(module.in_channels)
        details.update(arch=list(arch), input_dtype_tv=di, weight_dtype_tv=dw, output_dtype_tv=do, K=k, C=c)
        native = int(plain(module.algo)) == b.native
        details["policy_key"] = dict(family="native" if native else "implicit", dtypes=[di, dw, do],
                                     K=k, C=c, arch=list(arch), op="forward")
        name = "GEMM_CPP" if native else "CONV_CPP"
        tuner = getattr(b.ops, name, None)  # Actual ops alias; no substitute Python cache.
        details["instance"] = name
        if tuner is None:
            return dict(details, status="tuner_missing")
        if native:
            if data is None or not hasattr(data, "indice_pair_num") or not hasattr(data, "indice_pairs"):
                return dict(details, status="native_pair_data_missing_no_query")
            kv, capacity = math.prod(module.kernel_size), int(data.indice_pairs.shape[2])
            counts = [min(int(v), capacity) if int(v) != 0 else 0 for v in data.indice_pair_num.detach().cpu().tolist()]
            if module.subm and all(v == 0 for v in counts):
                return dict(details, status="native_center_only_no_tuner")
            profile_index = kv//2-1 if module.subm else kv//2
            if counts[profile_index] == 0:
                profile_index = max(range(len(counts)), key=lambda i: counts[i])
            nhot = counts[profile_index]
            if nhot <= 0:
                return dict(details, status="native_no_positive_profile_no_query")
            trans_b = bool(b.constants.ALL_WEIGHT_IS_KRSC or not b.constants.FILTER_HWIO)
            filter_shape = [k, c] if trans_b else [c, k]
            query = (di, dw, do, list(features.shape), filter_shape, list(result.shape), False, trans_b, False,
                     arch, b.shuffle_ac, [nhot], [], [nhot], b.forward_hint)
            details["profile_index"] = profile_index
            details["nhot_profile"] = nhot
            details["query_arguments"] = plain(query)
            details["cache_key_semantics"] = "input/weight/output dtype, N_gemm=out_channels, K_gemm=in_channels"
        else:
            # Match installed convops.py:2142-2147 exactly; it omits optional
            # mask_width/dynamic_mask, so their defaults are -1/False here too.
            query = (b.conv_forward, di, dw, do, k, c, arch, -1, False)
            details["query_arguments"] = plain(query)
            details["cache_key_semantics"] = "input/weight/output dtype,K,C,arch,-1,False"
        try:
            selected, exists = tuner.get_tuned_algo(*query)
        except Exception as exc:
            return dict(details, status="cache_query_error", error=type(exc).__name__+": "+str(exc))
        if not exists:
            return dict(details, status="miss")
        descriptor = selected.algo_desp
        return dict(details, status="hit", splitk=int(selected.splitk), selected_arch=plain(selected.arch),
            descriptor_repr=repr(descriptor), descriptor={field: plain(getattr(descriptor, field))
            for field in DESCRIPTOR_FIELDS if hasattr(descriptor, field)})

    def report(self):
        b = self._backend
        return deepcopy(dict(schema="spconv_readonly_algorithm_observation_v1", modules=self._modules, records=self._records,
            modules_registered=len(self._modules), completed_calls=sum(r["observation_status"] == "recorded" for r in self._records),
            observed_calls=len(self._records), attached=bool(self._handles), errors=self._errors,
            runtime=None if b is None else dict(torch=str(b.torch.__version__), synthetic_cpu_backend=bool(b.synthetic),
                torch_matmul_allow_tf32=bool(b.torch.backends.cuda.matmul.allow_tf32),
                torch_cudnn_allow_tf32=bool(b.torch.backends.cudnn.allow_tf32),
                spconv_allow_tf32=bool(b.constants.SPCONV_ALLOW_TF32)),
            scope="Sparse-convolution module boundaries plus already-cached actual C++ tuner choice; no GT, no tuning, no algorithm changes",
            limitation="CPU tensor hashing synchronizes/copies and may affect first-call profiling timing; compare equally instrumented fresh processes. A cache hit after forward records current choice, not a causal proof.",
            observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def self_test():
    import torch
    class FakeTuner:
        def __init__(self, mode="hit"):
            self.mode, self.queries = mode, []
        def tune_and_cache(self, *args):
            raise AssertionError("Observer must never tune")
        def get_tuned_algo(self, *args):
            self.queries.append(args)
            if self.mode == "error": raise RuntimeError("synthetic lookup error")
            if self.mode == "miss": return None, False
            return SimpleNamespace(algo_desp=SimpleNamespace(algo="Simt", tile_shape=(32, 64, 16),
                warp_tile_shape=(32, 32, 8), num_stage=2, dacc=0, dcomp=0), splitk=1, arch=(8, 0)), True
    class Sparse:
        def __init__(self, features, indices, data=None):
            self.features, self.indices = features, indices
            self.indice_dict = {} if data is None else data
            self.spatial_shape, self.batch_size = [8, 8, 8], 1
    class Conv(torch.nn.Module):
        def __init__(self, channels, algo, kernel, name):
            super().__init__()
            self.in_channels = self.out_channels = channels
            self.algo, self.kernel_size, self.indice_key = algo, [kernel]*3, name
            self.subm, self.inverse, self.conv1x1 = True, False, False
            self.weight = torch.nn.Parameter(torch.ones(channels, kernel, kernel, kernel, channels), requires_grad=False)
        def forward(self, value):
            n, kv = len(value.features), math.prod(self.kernel_size)
            data = dict(value.indice_dict)
            if self.algo == 0:
                item = SimpleNamespace(indices=value.indices, out_indices=value.indices,
                    indice_pairs=torch.zeros((2, kv, n), dtype=torch.int32), indice_pair_num=torch.full((kv,), n, dtype=torch.int32))
            else:
                item = SimpleNamespace(indices=value.indices, out_indices=value.indices, pair_fwd=torch.zeros((kv, n), dtype=torch.int32),
                    pair_mask_fwd_splits=[torch.ones(n, dtype=torch.int32)], mask_argsort_fwd_splits=[torch.arange(n, dtype=torch.int32)])
            data[self.indice_key] = item
            return Sparse(value.features+1, value.indices, data)
    model = torch.nn.Sequential(Conv(4, 0, 5, "stem"), Conv(4, 1, 3, "cpe")).eval()
    ops = SimpleNamespace(SPCONV_CPP_GEMM=True, GEMM_CPP=FakeTuner(), CONV_CPP=FakeTuner())
    b = SimpleNamespace(torch=torch, sparse_type=Conv, ops=ops, dtype_map={torch.float32: 0}, native=0,
        forward_hint=1, conv_forward=0, shuffle_ac=1, synthetic=True, arch=lambda _: (8, 0),
        constants=SimpleNamespace(ALL_WEIGHT_IS_KRSC=True, FILTER_HWIO=False, SPCONV_ALLOW_TF32=False))
    inputs = Sparse(torch.arange(12, dtype=torch.float32).view(3, 4), torch.zeros((3, 4), dtype=torch.int32))
    expected = model(inputs).features.clone()
    observer = SpconvAlgorithmObserver(_backend=b)
    with observer.attach(model, tag="cpu_fake_fragment"):
        actual = model(inputs)
        assert torch.equal(expected, actual.features)
    report = observer.report()
    assert report["modules_registered"] == report["completed_calls"] == 2 and not report["attached"]
    assert all(r["tuner"]["status"] == "hit" and not r["tuner"]["tune_called"] for r in report["records"])
    assert report["records"][0]["output"]["features"]["sha256"] == report["records"][1]["input"]["features"]["sha256"]
    assert ops.GEMM_CPP.queries[0][3:9] == ([3, 4], [4, 4], [3, 4], False, True, False)
    assert ops.GEMM_CPP.queries[0][11:15] == ([3], [], [3], 1)
    assert ops.CONV_CPP.queries[0] == (0, 0, 0, 0, 4, 4, (8, 0), -1, False)
    model(inputs)
    assert observer.report()["observed_calls"] == 2
    for mode in ("miss", "error"):
        ops.CONV_CPP.mode = mode
        item = SpconvAlgorithmObserver(_backend=b)
        with item.attach(model): model(inputs)
        assert item.report()["records"][1]["tuner"]["status"] == ("miss" if mode == "miss" else "cache_query_error")
    assert inputs.features.equal(torch.arange(12, dtype=torch.float32).view(3, 4))
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    return dict(passed=True, checks=["two sparse modules observed", "Native exact signature", "Implicit exact signature",
        "features/indices hashed", "no output/input mutation", "no tuning on miss/error", "hooks removed"],
        scope="CPU fake SparseConvolution/tuner only; no spconv import or CUDA invocation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Library only; use --self-test for CPU fake-object tests")
    print(json.dumps(self_test(), indent=2))
