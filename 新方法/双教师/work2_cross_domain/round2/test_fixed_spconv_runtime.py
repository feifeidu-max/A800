"""CPU fake-ops tests for fixed_spconv_runtime. No spconv/cumm import, CUDA or files.

python -I -B test_fixed_spconv_runtime.py
"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

LOADER = importlib.util.spec_from_file_location("authored_fixed_runtime", Path(__file__).with_name("fixed_spconv_runtime.py"))
runtime = importlib.util.module_from_spec(LOADER)
LOADER.loader.exec_module(runtime)


class Descriptor:
    def __init__(self, name):
        self.name = name
        self.dtype_a = self.dtype_b = self.dtype_c = 7  # Deliberately not a guessed production TV dtype.
        self.split_k_parallel = False
        self.trans_a, self.trans_b, self.trans_c, self.shuffle_type = False, True, False, 1
        self.op_type, self.ndim, self.dynamic_mask, self.is_int8_inference = 0, 3, False, False

    def copy(self):
        return deepcopy(self)

    def __repr__(self):
        return "actual-observer-descriptor-" + self.name


class Tuner:
    def __init__(self, descriptors):
        assert len(descriptors) == 1
        self.descriptors = descriptors
        self.forward_calls, self.queries = 0, []
        self.splitk, self.exists, self.arch, self.descriptor_override = 1, True, (8, 0), None

    def execute(self):
        self.forward_calls += 1

    def get_tuned_algo(self, *query):
        self.queries.append(query)
        return SimpleNamespace(algo_desp=self.descriptor_override or self.descriptors[0],
                               splitk=self.splitk, arch=self.arch), bool(self.exists and self.forward_calls)


def fixture():
    original_aliases = {name: object() for name in runtime.ALIASES}
    ops = SimpleNamespace(**original_aliases, SPCONV_CPP_GEMM=True)
    counters = dict(native=0, implicit=0)
    controls = dict(raise_native=False, raise_implicit=False, nested=False, alias_conflict=False)
    objects = {}

    def indice_conv(features, filters, indice_pairs, indice_pair_num, num_activate_out,
                    inverse=False, subm=False, algo=0, timer=None, bias=None,
                    act_alpha=0., act_beta=0., act_type=0):
        counters["native"] += 1
        if controls["raise_native"]:
            raise ArithmeticError("fake Native failure")
        if controls["nested"]:
            ops.indice_conv(features, filters, indice_pairs, indice_pair_num, num_activate_out,
                            inverse=inverse, subm=subm, algo=algo)
        if bool((indice_pair_num != 0).any()):
            assert ops.GEMM_CPP is not original_aliases["GEMM_CPP"]
            ops.GEMM_CPP.execute()
        else:
            assert ops.GEMM_CPP is original_aliases["GEMM_CPP"]
        out = torch.ones(num_activate_out, filters.shape[0], dtype=features.dtype)
        objects["native"] = out
        if controls["alias_conflict"]:
            ops.GEMM_CPP = object()
        return out

    def implicit_gemm(features, filters, pair_fwd, pair_mask_fwd_splits, mask_argsort_fwd_splits,
                      num_activate_out, masks, is_train, is_subm, timer=None, fp32_accum=None,
                      bias=None, act_alpha=0., act_beta=0., act_type=0, output_scale=1., scale=None,
                      output_add=None, output_add_scale=0., output_dtype=None):
        counters["implicit"] += 1
        assert ops.CONV_CPP is not original_aliases["CONV_CPP"]
        if controls["raise_implicit"]:
            raise ArithmeticError("fake implicit failure")
        ops.CONV_CPP.execute()
        objects["implicit_bias"] = bias
        out = torch.ones(num_activate_out, filters.shape[0], dtype=features.dtype)
        result = (out, None, 32)
        objects["implicit"] = result
        return result

    ops.indice_conv, ops.implicit_gemm = indice_conv, implicit_gemm
    pools = dict(native=[Descriptor("native"), Descriptor("unused-native")],
                 implicit=[Descriptor("implicit"), Descriptor("unused-implicit")])
    b = SimpleNamespace(torch=torch, ops=ops, constants=SimpleNamespace(ALL_WEIGHT_IS_KRSC=True, SPCONV_ALLOW_TF32=False),
        synthetic=True, dtype_map={torch.float32: 7}, native=0, conv_forward=0, forward_hint=1, shuffle_ac=1,
        no_activation=0, arch=lambda _: (8, 0), pools=pools, factories=dict(native=Tuner, implicit=Tuner),
        provenance=dict(spconv="2.3.6-fake", torch=str(torch.__version__), cuda=None, cumm="fake", modules={}))
    entries = []
    for family in ("native", "implicit"):
        key = dict(family=family, dtypes=[7, 7, 7], K=3, C=2, arch=[8, 0], op="forward")
        q = ([7, 7, 7, [4, 2], [3, 2], [4, 3], False, True, False, [8, 0], 1, [2], [], [2], 1]
             if family == "native" else [0, 7, 7, 7, 3, 2, [8, 0], -1, False])
        entries.append(dict(policy_key=key, descriptor_repr=repr(pools[family][0]), splitk=1, query_arguments=q))
    policy = dict(schema=runtime.POLICY_SCHEMA, observer_source_sha256="a" * 64,
                  observer_report_sha256="b" * 64, entries=entries)
    policy["policy_sha256"] = runtime.canonical_hash(policy)
    return b, policy, counters, controls, objects


def native_args(n=4, c=2, k=3, zeros=False):
    counts = torch.zeros(125, dtype=torch.int32)
    if not zeros:
        counts[61] = 9  # Capacity clamps this to2; uses actual profiling rule.
    return dict(features=torch.ones(n, c), filters=torch.ones(k, 5, 5, 5, c),
        indice_pairs=torch.zeros((2, 125, 2), dtype=torch.int32), indice_pair_num=counts,
        num_activate_out=n, subm=True)


def implicit_args(n=4, c=2, k=3):
    return dict(features=torch.ones(n, c), filters=torch.ones(k, 3, 3, 3, c),
        pair_fwd=torch.zeros((27, n), dtype=torch.int32), pair_mask_fwd_splits=[torch.zeros(n, dtype=torch.int32)],
        mask_argsort_fwd_splits=[torch.arange(n, dtype=torch.int32)], num_activate_out=n,
        masks=[1], is_train=False, is_subm=True)


def resign(policy):
    policy["policy_sha256"] = runtime.canonical_hash({k: v for k, v in policy.items() if k != "policy_sha256"})
    return policy


class FixedRuntimeTests(unittest.TestCase):
    def test_real_signature_binding_singleton_output_identity_and_alias_restore(self):
        b, policy, counters, controls, objects = fixture()
        functions = (b.ops.indice_conv, b.ops.implicit_gemm)
        aliases = {k: getattr(b.ops, k) for k in runtime.ALIASES}
        state = runtime.install(policy, expected_policy_sha256=policy["policy_sha256"], _backend_for_test=b)
        with torch.no_grad():
            a = b.ops.indice_conv(**native_args())
            result = b.ops.implicit_gemm(**implicit_args())
            self.assertIs(a, objects["native"])
            self.assertIs(result, objects["implicit"])
            self.assertEqual(len(result), 3)
            self.assertIsNone(result[1])
            self.assertEqual(result[2], 32)
            b.ops.indice_conv(**native_args(n=7))  # M is deliberately NOT a policy/cache identity.
        self.assertTrue(all(getattr(b.ops, k) is v for k, v in aliases.items()))
        metadata = state.metadata()
        self.assertEqual(metadata["calls"], 3)
        queries = list(metadata["last_queries"].values())
        native = next(x for x in queries if x["native_profile"] is not None)
        self.assertEqual(native["native_profile"], dict(center_only=False, profile_index=61, nhot=2))
        self.assertEqual(native["query_arguments"][3], [7, 2])
        self.assertEqual(native["query_arguments"][4], [3, 2])
        self.assertTrue(all(x["constructor_candidates"] == 1 for x in metadata["per_key"]))
        identity_hash = metadata["identity_sha256"]
        state.remove()
        self.assertEqual((b.ops.indice_conv, b.ops.implicit_gemm), functions)
        self.assertFalse(state.metadata()["installed"])
        self.assertEqual(state.metadata()["identity_sha256"], identity_hash)
        self.assertTrue(state.metadata()["identity"]["single_descriptor_profiling_may_occur"])

    def test_frozen_source_implicit_bias_is_forwarded_unchanged(self):
        b, policy, counters, _, objects = fixture()
        state = runtime.install(policy, _backend_for_test=b)
        args = implicit_args()
        bias = torch.arange(3, dtype=torch.float32)
        args["bias"] = bias
        with torch.no_grad():
            output = b.ops.implicit_gemm(**args)
        self.assertIs(objects["implicit_bias"], bias)
        self.assertIs(output, objects["implicit"])
        self.assertEqual(counters["implicit"], 1)
        self.assertFalse(state.metadata()["poisoned"])
        state.remove()
        for invalid in (torch.ones(4), torch.ones(3, dtype=torch.float64),
                        torch.ones(3, requires_grad=True), torch.ones(6)[::2]):
            b, policy, counters, _, _ = fixture()
            state = runtime.install(policy, _backend_for_test=b)
            args = implicit_args()
            args["bias"] = invalid
            with torch.no_grad(), self.assertRaises(runtime.RuntimeBoundaryError):
                b.ops.implicit_gemm(**args)
            self.assertEqual(counters["implicit"], 0)
            state.remove()

    def test_unknown_key_and_forward_boundary_fail_before_original_op(self):
        for family, mutate in (("native", lambda x: x.update(filters=torch.ones(4, 5, 5, 5, 2))),
                               ("native", lambda x: x.update(inverse=True)),
                               ("native", lambda x: x.update(subm=False)),
                               ("implicit", lambda x: x.update(is_train=True)),
                               ("implicit", lambda x: x.update(fp32_accum=True)),
                               ("implicit", lambda x: x.update(output_scale=.5))):
            b, policy, counters, _, _ = fixture()
            state = runtime.install(policy, _backend_for_test=b)
            args = native_args() if family == "native" else implicit_args()
            mutate(args)
            function = b.ops.indice_conv if family == "native" else b.ops.implicit_gemm
            with torch.no_grad(), self.assertRaises(runtime.RuntimeBoundaryError):
                function(**args)
            self.assertEqual(counters[family], 0)
            self.assertTrue(state.metadata()["poisoned"])
            state.remove()
        b, policy, counters, _, _ = fixture()
        state = runtime.install(policy, _backend_for_test=b)
        with self.assertRaises(runtime.RuntimeBoundaryError):
            b.ops.indice_conv(**native_args())  # Grad-enabled context rejected even for frozen tensors.
        self.assertEqual(counters["native"], 0)
        state.remove()

    def test_original_exceptions_and_cache_choice_failure_restore_alias(self):
        for condition in ("raise_native", "raise_implicit", "alias_conflict", "wrong_descriptor", "splitk", "miss", "arch"):
            b, policy, counters, controls, _ = fixture()
            aliases = {k: getattr(b.ops, k) for k in runtime.ALIASES}
            state = runtime.install(policy, _backend_for_test=b)
            family = "implicit" if condition == "raise_implicit" else "native"
            token = runtime.canonical_hash(policy["entries"][0]["policy_key"])
            if condition in controls:
                controls[condition] = True
            elif condition == "wrong_descriptor":
                state._tuners[token].descriptor_override = Descriptor("not-policy")
            elif condition == "splitk":
                state._tuners[token].splitk = 2
            elif condition == "miss":
                state._tuners[token].exists = False
            else:
                state._tuners[token].arch = (9, 0)
            with torch.no_grad(), self.assertRaises((ArithmeticError, runtime.RuntimeBoundaryError)):
                (b.ops.implicit_gemm(**implicit_args()) if family == "implicit" else b.ops.indice_conv(**native_args()))
            self.assertTrue(all(getattr(b.ops, k) is v for k, v in aliases.items()))
            self.assertTrue(state.metadata()["poisoned"])
            state.remove()

    def test_center_only_skips_tuner_cache_but_requires_registered_key(self):
        b, policy, counters, _, objects = fixture()
        state = runtime.install(policy, _backend_for_test=b)
        token = runtime.canonical_hash(policy["entries"][0]["policy_key"])
        state._tuners[token].exists = False
        with torch.no_grad():
            actual = b.ops.indice_conv(**native_args(zeros=True))
        self.assertIs(actual, objects["native"])
        self.assertEqual(state._tuners[token].queries, [])
        self.assertEqual(state.metadata()["center_only_calls"], 1)
        self.assertEqual(state._tuners[token].forward_calls, 0)
        state.remove()
        counts = [0] * 125
        counts[7] = counts[9] = 4
        self.assertEqual(runtime._native_profile(counts, 10, 125)["profile_index"], 7)

    def test_policy_rejects_ambiguity_hash_and_unobserved_options(self):
        for mode in ("hash", "duplicate_key", "duplicate_repr", "splitk", "query", "extra_field", "unknown_repr"):
            b, policy, _, _, _ = fixture()
            original = b.ops.indice_conv
            if mode == "hash":
                policy["policy_sha256"] = "0" * 64
            elif mode == "duplicate_key":
                policy["entries"].append(deepcopy(policy["entries"][0]))
            elif mode == "duplicate_repr":
                b.pools["native"].append(b.pools["native"][0].copy())
            elif mode == "splitk":
                policy["entries"][0]["splitk"] = 2
            elif mode == "query":
                policy["entries"][0]["query_arguments"][7] = False
            elif mode == "extra_field":
                policy["entries"][0]["score"] = 99
            else:
                policy["entries"][0]["descriptor_repr"] = "guessed-descriptor"
            if mode != "hash":
                resign(policy)
            with self.assertRaises(runtime.RuntimeBoundaryError):
                runtime.install(policy, _backend_for_test=b)
            self.assertIs(b.ops.indice_conv, original)

    def test_policy_builder_uses_observed_first_key_and_rejects_conflicts(self):
        _, policy, _, _, _ = fixture()
        records = []
        for entry in policy["entries"] * 2:
            key = entry["policy_key"]
            records.append(dict(call_index=len(records), observation_status="recorded",
                configuration=dict(training=False, subm=True, inverse=False, weight_dtype="torch.float32", K=3, C=2),
                input=dict(features=dict(dtype="torch.float32", device="cuda:0")),
                output=dict(features=dict(dtype="torch.float32", device="cuda:0")),
                tuner=dict(status="hit", read_only_cache_lookup=True, tune_called=False, cpp_gemm_enabled=True,
                    splitk=1, policy_key=key, arch=[8, 0], selected_arch=[8, 0], input_dtype_tv=7,
                    weight_dtype_tv=7, output_dtype_tv=7, descriptor=dict(dtype_a=7, dtype_b=7, dtype_c=7),
                    descriptor_repr=entry["descriptor_repr"], query_arguments=entry["query_arguments"])))
        report = dict(schema="cross_domain_observed_source_prefix_v1", complete=True, status="diagnosed",
            query_gt_loaded=False, source_verified_after=True, constructor_restored=True,
            cleanup_errors=[], instrumentation_error=None,
            observer_report=dict(schema="spconv_readonly_algorithm_observation_v1", attached=False, errors=[],
                runtime=dict(synthetic_cpu_backend=False), observed_calls=4, completed_calls=4,
                records=records, observer_source_sha256="a" * 64))
        report["report_sha256"] = runtime.canonical_hash(report)
        with mock.patch.object(Path, "read_text", return_value=json.dumps(report)):
            built = runtime.build_policy_from_observation("memory-observation.json")
        self.assertEqual(len(built["entries"]), 2)
        self.assertEqual(built["entries"], policy["entries"])
        for mode in ("multiple_descriptors", "nonhit", "nonfloat32", "multiple_arch"):
            bad = deepcopy(report)
            record = bad["observer_report"]["records"][-1]
            if mode == "multiple_descriptors":
                record["tuner"]["descriptor_repr"] = "different"
            elif mode == "nonhit":
                record["tuner"]["status"] = "miss"
            elif mode == "nonfloat32":
                record["input"]["features"]["dtype"] = "torch.float16"
            else:
                record["tuner"]["policy_key"]["arch"] = [9, 0]
                record["tuner"]["arch"] = record["tuner"]["selected_arch"] = [9, 0]
            bad["report_sha256"] = runtime.canonical_hash({k: v for k, v in bad.items() if k != "report_sha256"})
            with mock.patch.object(Path, "read_text", return_value=json.dumps(bad)), self.assertRaises(runtime.RuntimeBoundaryError):
                runtime.build_policy_from_observation("memory-observation.json")

    def test_reentrant_cross_thread_and_duplicate_install_rejected(self):
        b, policy, counters, controls, _ = fixture()
        aliases = {k: getattr(b.ops, k) for k in runtime.ALIASES}
        state = runtime.install(policy, _backend_for_test=b)
        with self.assertRaises(runtime.RuntimeBoundaryError):
            runtime.install(policy, _backend_for_test=b)
        errors = []
        def other_thread():
            try:
                with torch.no_grad():
                    b.ops.indice_conv(**native_args())
            except runtime.RuntimeBoundaryError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()
        self.assertEqual(len(errors), 1)
        self.assertEqual(counters["native"], 0)
        controls["nested"] = True
        with torch.no_grad(), self.assertRaises(runtime.RuntimeBoundaryError):
            b.ops.indice_conv(**native_args())
        self.assertTrue(all(getattr(b.ops, k) is v for k, v in aliases.items()))
        state.remove()


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
