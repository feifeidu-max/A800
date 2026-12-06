#!/usr/bin/env python3
"""ScanNet++ E6, 5-shot registrations 1..5. CPU-only: python -I -B.

verify: validate existing support seals, reporting missing ones as pending.
real: fit only registrations with all three validated support banks. Give
--phase1-root the result directory produced by phase1_scpp.py --regis all.
--core can point to the existing pinned core on a800; no checkpoint is loaded.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import types
import zipfile

CORE_SHA = "2df9d101357588b2367b5be860b4ea4cffb0cc5975da703232e8908fb3f8b7bd"
USER = Path("/chencen005/users/duqifei")
HOP_RUNS = USER / "work2_hop3d_readout_20261123_v3/runs"
DUAL_STAGE = USER / "hcis_fedfold_full_20261130_run01.k27jyP"
K, BASE, D, SEED = 30, 12, 256, 20261106
REGISTERS = (1, 2, 3, 4, 5)
ROLES = ("hop3d", "dual", "phase1")
DATASET_ALIASES = frozenset({"ScanNetpp", "ScanNetPP", "ScanNet++"})
TAXONOMY = "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py"
TAXONOMY_SHA = "44a93927c9c9478ec01b430821581af350feb57ab6c8dd7a72f1b2d2b2a257ab"
# Native task columns, not sorted Top100 IDs and not the Phase1 head order.
RAW_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7, 27, 61, 28, 18, 37, 24, 38, 76)
NAMES = ("wall", "floor", "door", "ceiling", "table", "window", "box", "ceiling lamp", "light switch", "cabinet",
         "chair", "heater", "monitor", "whiteboard", "office chair", "bottle", "doorframe", "keyboard", "window frame",
         "mouse", "paper", "blinds", "trash can", "telephone", "book", "shelf", "sink", "windowsill", "bag", "smoke detector")
# External pins: HOP3D support seal and canonical sorted selected-row keys.
HOP_PINS = {
    1: ("4a548028f1512c182f14082d8e37acb1c6d8ab54ff93904d3f749b90c90fb27f", "1a1e4339964427c5bed4e85cf2956a5a85d9fc0ef2c8c33b767a19274dc655a8"),
    2: ("27b3f08577bd5c4e205a956d90e5397852ca3a7df5ff7c41940dce1871f12722", "3687ea26a46abcf7d6a998480b7c4b5e0a031c7b370fbd60daed57f8eec62a4a"),
    3: ("c9ae5b8fb6cd6474e0575ca9a1866d819e8339639acce664a2a19c58fc773ccc", "2585cfdb845299b39a1763477409d1b668fe8443ea5e62c6d6acba7075b53029"),
    4: ("19ede3c06e75fa5d31983f8cf246d40de00fe2431784c977089dea03eff20119", "0bdc3e07b9fc5f271741286b814fb6abe8d2bee84c8fa7c05bc4ac975725dac5"),
    5: ("09209e21392fd4429214e6d87ad15b313043fd7729559780d77412331d606305", "a95d1779b22d49b61253eafb4ab38082321a83a2fce893e12e03533a3e03ac93"),
}
# (config, checkpoint, frozen model-state); independent of the newly written seals.
DUAL_PINS = {
    1: ("d379c398298b742ccfaf37f55e8832232fe4b6314ae944cd9243bb4a777e0ba8",
        "eb87de929c9733c1a054d7669d19f688d8e65ddcd2a206e4f4dab2f00d84e707", "bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac"),
    2: ("5a4a1332e2f2510d1a511dda6c54c4f437a92ee07764c045f1357d2216a053f6",
        "e8826f394bbbd60e6da88cc6a1bb439713370d299df45127662417bace3dea35", "24fca9bfd6d0838e9005e69513fe36c7b13a17f5ad83d8fe20aa40094272b0f3"),
    3: ("cc650ada938f8a9de163a8310372d4f1e7c418d62baf71d10fabb50a2b27b119",
        "c060683be14bb8fafdcee77a777a7b7c6838eb9c8b90077e06fc65be3ab5e2ac", "5814b4eb362332f9fbba645826925a9d71136a5f479f7ac72bc2ef21effbfe6"),
    4: ("cfc657cd2dfa110e5e00524044e6773e6a289aaec3296ca649af9589d7c73e0e",
        "cd085176ee87241f8d0476e2e2a43fb6012d9de03bd8aac737313a64e80bd1b8", "cea3078877ffefd36d099c4f60b43c06895d8224d192b0c09498050c24b9e0ad"),
    5: ("8c0ce8fd05fba0bcd3ecf874e34df710fb8e6ee9e06315586e132b2e1950493e",
        "9d58d2c21ea84872f6f5e2472cb2c84397428b0b6c92badd99fb5ccac6bdc8b1", "56ce8cf8f1c6fd51833c4788536ebf36232cb3a773126b6d6fcb1dc4c56920c0"),
}
PHASE1_PIN = ("1a8bea5b21e8b532fd7027aba828b05fa4f4305f2c7f405ffc7da9e475fb74e3",
              "b52d9c3230b46e5b30ab0699f667624d8d508f6c5b577b9249d72e04699c7331", "65359e694f01dc9b01eac154a823f6280d06ee8167485f8f5f54cb35e479712f")
COLUMNS = ("scene", "point_id", "label", "room", "feat")
FILE_NAMES = ("plan.json", "support_manifest.json", "identity.json", "bank.npz")
CHUNK = re.compile(r"([0-9a-f]{10})_[0-9]+")
NATIVE_VOCABULARY = {"class_order": "base_first_native_local_indices", "class_names": NAMES, "raw_class_ids": RAW_IDS,
                     "raw_id_semantics": "zero-based ScanNet++ Top100 category index", "num_base": BASE,
                     "taxonomy_source_path": TAXONOMY, "taxonomy_source_sha256": TAXONOMY_SHA}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def key(r):
    return f"scpp_k5_r{r}"


def load_core(path):
    blob = path.read_bytes()
    need(hashlib.sha256(blob).hexdigest() == CORE_SHA, "foundation_personalization.py hash mismatch")
    core = types.ModuleType("hcis_frozen_e6_core")
    core.__file__ = str(path)
    exec(compile(blob, str(path), "exec"), core.__dict__)
    return core


def own_input(path):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_relative_to(USER)
         and path.stat().st_uid == os.getuid(), "support artifact must be a canonical same-owner path under a800 user root")
    return path


def native_dataset(spellings):
    need(len(spellings) == 1 and spellings <= DATASET_ALIASES, "unknown or inconsistent ScanNet++ spelling in support manifest")
    return next(iter(spellings))


def bank_arrays(core, blob):
    np = core.np
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [m.filename for m in z.infolist()]
        need(len(names) == len(set(names)) and all(k + ".npy" in names for k in COLUMNS)
             and sum(m.file_size for m in z.infolist()) <= core.MAX_BYTES, "invalid support-bank archive")
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as z:
        bank = {k: z[k] for k in COLUMNS}
    scene, point, label, room, feat = (bank[k] for k in COLUMNS)
    n = label.size
    need(n > 0 and all(a.shape == (n,) for a in (scene, point, label, room))
         and scene.dtype.kind == room.dtype.kind == "U" and point.dtype.kind in "iu" and label.dtype.kind in "iu"
         and np.all(point >= 0) and np.all((label >= 0) & (label < K)) and feat.shape == (n, D)
         and feat.dtype == np.float32 and np.isfinite(feat).all(), "bad raw support arrays or class labels outside 0..29")
    keys = core.bank_keys(bank)
    need(len({(s, i) for s, i, _ in keys}) == n, "duplicate raw (scene, point_id) rows")
    return bank, keys


def site_contract(manifest, plan):
    sites, spellings, exposure = {}, set(), {}
    for item in manifest["scenes"]:
        s, room, allowed, limit, c = (item[k] for k in ("scene", "room", "allowed_classes", "raw_points", "checks"))
        m = CHUNK.fullmatch(s)
        need(s not in sites and m is not None and m[1] == room == plan["scene_parents"].get(s)
             and allowed == plan["allowed_by_scene"].get(s) and bool(allowed)
             and len(set(allowed)) == len(allowed) and all(type(v) is int and 0 <= v < K for v in allowed)
             and type(limit) is int and limit > 0 and c["raw_points"] == limit
             and item["same_pass_checked"] is True and c["same_forward"] is True
             and c["query_gt_loaded"] is False and c["point_id_is_raw_row"] is True and c["feature_dim"] == D
             and c["class_order"] == "base_first", "invalid train chunk, authorization or raw-row provenance")
        spellings.add(c["dataset"])
        state = str(c.get("support_train_exposure", "unknown"))
        exposure[state] = exposure.get(state, 0) + 1
        sites[s] = (room, tuple(allowed), limit)
    need(set(sites) == set(plan["scenes"]) == set(plan["allowed_by_scene"]) == set(plan["scene_parents"])
         and len(sites) == len(plan["scenes"]), "support manifest and plan inventories differ")
    return sites, native_dataset(spellings), exposure


def source_contract(seal, evidence, role, r, hop):
    tags, extra, files = (seal[k] for k in ("inputs", "extra", "files"))
    identity = (tags["config_sha256"], tags["checkpoint_sha256"], evidence["model_state_sha256"])
    if role == "hop3d":
        need(tags["teacher_control"] == "no_extra_dualteacher_anchor"
             and extra["source_model"] == "HOP3D_same_protocol_reproduction"
             and extra["dual_teacher_checkpoint_reuse"] is False, "wrong sealed HOP3D source")
    elif role == "dual":
        need(identity == DUAL_PINS[r] and tags["plan_reference_sha256"] == hop["bound_files"]["plan.json"]
             and extra["same_backbone"] is True and extra["source_model"] == "DualTeacher_frozen_student"
             and extra["source_model_update_count"] == 0 and extra["query_gt_loaded"] is False
             and extra["query_data_read"] is False and extra["anchor_bank_read"] is False
             and extra["class_order"] == "base_first" and tuple(extra["raw_class_ids"]) == RAW_IDS
             and tuple(extra["class_names"]) == NAMES, "wrong sealed dual source, reference or native vocabulary")
    else:
        need(identity == PHASE1_PIN and tags["teacher_control"] == "frozen_exact_phase1_backbone_only"
             and tags["reference_seal_sha256"] == hop["seal_sha256"]
             and tags["reference_bank_sha256"] == hop["bound_files"]["bank.npz"]
             and tags["reference_plan_sha256"] == hop["bound_files"]["plan.json"]
             and tags["reference_plan_payload_sha256"] == hop["plan_sha256"]
             and tags["paired_key_sha256"] == extra["paired_key_sha256"] == HOP_PINS[r][1]
             and extra["source_head_used"] is False and extra["train_segment_loaded"] is False
             and extra["query_gt_loaded"] is False and extra["query_data_read"] is False,
             "wrong sealed Phase1 support lineage or extraction scope")


def load_support(core, path, role, r, reference=None):
    own_input(path)
    blob = core.read_blob(own_input(path / "seal.json"))
    digest = core.sha(blob)
    need(role != "hop3d" or digest == HOP_PINS[r][0], "unexpected historical HOP3D seal hash")
    seal = json.loads(blob)
    need(tuple(seal[k] for k in ("schema_version", "status", "stage", "key", "seed")) ==
         (1, "complete", "support", key(r), SEED), "expected a completed support-only seal for this register")
    tags, files = seal["inputs"], seal["files"]
    need(tuple(tags[k] for k in ("dataset", "key", "shot", "regis")) == ("scpp", key(r), 5, r)
         and tags["source_sha256"].get(TAXONOMY) == TAXONOMY_SHA, "wrong registration or taxonomy source")

    def sealed(name):
        raw = core.read_blob(own_input(path / name))
        need(core.sha(raw) == files[name], "sealed support bytes changed: " + name)
        return raw

    ident, plan, manifest = (json.loads(sealed(f)) for f in ("identity.json", "plan.json", "support_manifest.json"))
    state = ident["model_state_sha256"]
    need(ident["inputs"] == tags and ident["seed"] == SEED and state == seal["extra"]["model_state_sha256"]
         and all(core.valid_sha(x) for x in (state, tags["config_sha256"], tags["checkpoint_sha256"])),
         "identity not bound to the support seal")
    need(tuple(plan[k] for k in ("split", "shot", "regis", "seed", "num_classes", "num_base")) == ("train", 5, r, SEED, K, BASE)
         and plan["registration_sha256"] == tags["support_sha256"]
         and all(core.valid_sha(plan[k]) for k in ("registration_sha256", "registration_entries_sha256"))
         and plan["plan_sha256"] == manifest["plan_sha256"] == core.json_sha({k: v for k, v in plan.items() if k != "plan_sha256"})
         and manifest["mode"] == "full" and manifest["same_pass_checked"] is True, "plan or training-support registration mismatch")
    registration = {"dataset": "scpp", "shot": 5, "regis": r, "seed": SEED, "classes": K, "num_base": BASE,
                    "class_order": "base_first", "registration_sha256": plan["registration_sha256"],
                    "registration_entries_sha256": plan["registration_entries_sha256"]}
    sites, spelling, exposure = site_contract(manifest, plan)
    evidence = {"status": "verified", "path": str(path), "seal_sha256": digest,
                "bound_files": {f: files[f] for f in FILE_NAMES}, "plan_sha256": plan["plan_sha256"],
                "model_state_sha256": state, "checkpoint_sha256": tags["checkpoint_sha256"], "config_sha256": tags["config_sha256"],
                "manifest_dataset_spelling": spelling, "manifest_scenes": len(sites),
                "manifest_support_train_exposure_by_scene": exposure}
    source_contract(seal, evidence, role, r, reference[1] if reference else None)
    if reference:
        need(registration == reference[2] and sites == reference[3], "sources do not share this exact registration and raw scene authorization")
    bank, keys = bank_arrays(core, sealed("bank.npz"))
    need(all(s in sites and room == sites[s][0] and y in sites[s][1] and i < sites[s][2]
             for (s, i, y), room in zip(keys, bank["room"].tolist())), "point outside sealed training authorization")
    key_sha = core.json_sha(sorted(keys))
    need(role not in ("hop3d", "phase1") or key_sha == HOP_PINS[r][1], "pinned HOP3D/Phase1 raw whitelist changed")
    evidence.update(rows=len(keys), native_classes_present=int(len(core.np.unique(bank["label"]))), selected_key_sha256=key_sha)
    return bank, evidence, registration, sites


def source_paths(args, r):
    k = key(r)
    return {"hop3d": HOP_RUNS / f"{k}_support_s{SEED}_a1", "dual": args.dual_stage / f"{k}_dual_support/result",
            "phase1": (args.phase1_root / k if args.phase1_root is not None else None)}


def verified_sources(core, args, r):
    loaded, evidence = {}, {}
    for role, path in source_paths(args, r).items():
        if path is None or not (path / "seal.json").is_file():
            need(role != "hop3d", "missing independently pinned HOP3D support seal")
            evidence[role] = {"status": "pending_support_seal", "path": str(path) if path is not None else None}
            continue
        try:
            data = load_support(core, path, role, r, loaded.get("hop3d"))
        except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{key(r)} {role}: {exc}") from exc
        loaded[role], evidence[role] = data, data[1]
    need(len({p[1]["model_state_sha256"] for p in loaded.values()}) == len(loaded)
         and len({p[1]["checkpoint_sha256"] for p in loaded.values()}) == len(loaded), "two source labels reuse a backbone or checkpoint")
    return loaded, evidence


def save_candidates(core, result, ws, target, evidence):
    if not ws:
        return
    np = core.np
    need(all(w.shape == (D, K) and w.dtype == np.float64 and np.isfinite(w).all() for w in ws.values()),
         "invalid frozen candidate interface")
    with target.open("xb") as f:
        np.savez(f, **ws)
    with np.load(target, allow_pickle=False) as z:
        need(set(z.files) == set(ws) and all(np.array_equal(z[k], w) for k, w in ws.items()), "candidate roundtrip mismatch")
    result["candidate_archive"] = {"server_path": str(target), "sha256": core.sha(target.read_bytes()), "keys": sorted(ws),
                                   "shape": [D, K], "dtype": "float64", "forward": "unchanged frozen feature hook -> X @ W",
                                   "state": "full_matched_support_fit_not_OOF", "temperature": 1.0, "alpha": 1.0,
                                   "native_vocabulary_sha256": core.json_sha(NATIVE_VOCABULARY),
                                   "backbone_model_sha256": {k: v["model_state_sha256"] for k, v in evidence.items()}}


def run_real(core, args, regs):
    started = time.monotonic()
    report = {"schema": "hcis_e6_scpp_support_attribution_v1", "core_sha256": CORE_SHA,
              "adapter_sha256": core.sha(Path(__file__).read_bytes()), "native_vocabulary": NATIVE_VOCABULARY,
              "mode": args.mode, "requested_registrations": regs, "registration_results": {},
              "scope": "pre-existing training support only; three sources required per registration; no query or point export",
              "runtime": {"device": "cpu", "blas_threads_requested": 2, "isolated_no_bytecode": True,
                          "numpy_allow_pickle": False, "query_data_read": False, "weights_or_features_transferred": False}}
    out = None
    if args.mode == "real":
        stage = own_input(Path(__file__).resolve().parent)
        out = args.out
        need(stage.parent == USER and stage.name.startswith("hcis_e6_") and stage.stat().st_mode & 0o077 == 0
             and out.is_absolute() and out.parent == stage and not out.exists() and not out.is_symlink(),
             "real output requires a fresh private hcis_e6_* stage under the same user")
    ready = {}
    for r in regs:
        loaded, evidence = verified_sources(core, args, r)
        rec = {"status": "pending_support" if len(loaded) != len(ROLES) else "verified_three_support_sources", "source_evidence": evidence}
        report["registration_results"][key(r)] = rec
        if len(loaded) == len(ROLES):
            ready[r] = loaded
    if ready and out is not None:
        out.mkdir(mode=0o700)
    for r, loaded in ready.items():
        k = key(r)
        rec = report["registration_results"][k]
        banks, reg = {role: loaded[role][0] for role in ROLES}, loaded["hop3d"][2]
        if out is None:
            _, _, _, pairing = core.align(banks, K)
            rec.update(registration=reg, pairing=pairing)
        else:
            result, candidates = core.run(banks, reg, include_classwise=True)
            rec.update(result)
            slot = out / k
            slot.mkdir(mode=0o700)
            save_candidates(core, rec, candidates, slot / "e6_candidates.npz", rec["source_evidence"])
    expected = "complete" if out is not None else "verified_three_support_sources"
    finished = [r for r in regs if report["registration_results"][key(r)]["status"] == expected]
    report.update(verified_three_sources=list(ready), completed_registrations=finished,
                  status=expected if len(finished) == len(regs) else ("partial" if ready else "pending_support"))
    report["runtime"]["seconds"] = time.monotonic() - started
    if out is not None and ready:
        core.save_json(out / "e6_scpp_summary.json", report)
    print(json.dumps(report, allow_nan=False, ensure_ascii=True, sort_keys=True))
    return 0 if len(finished) == len(regs) else 3


def selftest(core):
    np = core.np
    assert native_dataset({"ScanNetpp"}) == "ScanNetpp" and native_dataset({"ScanNet++"}) == "ScanNet++"
    for bad in ({"ScanNet200"}, {"ScanNetpp", "ScanNet++"}, set()):
        try:
            native_dataset(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid manifest spelling accepted")
    rng = np.random.default_rng(SEED)
    y = np.tile(np.repeat(np.arange(K, dtype=np.int64), 2), 10)
    room = np.repeat(np.array([f"{i:010x}" for i in range(10)]), K * 2)
    scene = np.char.add(room, "_0")
    p = np.tile(np.arange(K * 2, dtype=np.int64), 10)
    blobs = core.np.eye(K, D)[y]
    banks = {}
    for i, role in enumerate(ROLES):
        label = y.copy()
        order = rng.permutation(len(y))
        if role == "dual":
            order = order[order != 0]
        if role == "phase1":
            label[5] = 3  # same raw point, deliberately discordant class
        raw = dict(scene=scene[order], point_id=p[order], label=label[order], room=room[order],
                   feat=(blobs + rng.normal(0., 0.04 * (i + 1), blobs.shape))[order].astype(np.float32))
        stream = io.BytesIO()
        np.savez(stream, **raw)
        banks[role], _ = bank_arrays(core, stream.getvalue())
    result, ws = core.run(banks, {"dataset": "scpp", "shot": 5, "regis": 1, "seed": SEED, "classes": K, "num_base": BASE},
                          include_classwise=True)
    pairing = result["pairing"]
    need(result["status"] == "complete" and pairing["matched_rows"] == len(y) - 2
         and [pairing["by_backbone"][r]["discarded_rows"] for r in ROLES] == [2, 1, 2]
         and pairing["pairwise"]["hop3d__phase1"]["same_scene_point_id_discordant_label"] == 1
         and len(pairing["matched_by_class"]) == K and min(pairing["matched_by_class"]) > 0
         and result["holdout"]["train_test_room_overlap"] == 0 and result["holdout"]["folds"] == 10
         and all(w.dtype == np.float64 and w.shape == (D, K) for w in ws.values())
         and result["personalization"]["group_provenance"]["kind"] == "simulated_groups_not_buildings"
         and all(f"{r}__global" in ws for r in ROLES), "synthetic three-way alignment/OOF/candidate regression")
    print(json.dumps({"status": "passed", "synthetic_only": True, "core_sha256": CORE_SHA,
                      "classes": K, "folds": 10, "matched_rows": pairing["matched_rows"],
                      "discarded_by_model": {r: v["discarded_rows"] for r, v in pairing["by_backbone"].items()},
                      "candidate_count": len(ws)}, sort_keys=True))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("selftest", "verify", "real"))
    ap.add_argument("--core", type=Path, default=Path(__file__).with_name("foundation_personalization.py"))
    ap.add_argument("--regis", choices=("all", *map(str, REGISTERS)), default="all")
    ap.add_argument("--dual-stage", type=Path, default=DUAL_STAGE)
    ap.add_argument("--phase1-root", type=Path)
    ap.add_argument("--out", type=Path, help="new result directory for real mode")
    args = ap.parse_args()
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, "run with python -I -B")
    core = load_core(args.core if args.mode == "selftest" else own_input(args.core))
    if args.mode == "selftest":
        need(args.out is None and args.phase1_root is None, "selftest uses no real inputs or output path")
        return selftest(core)
    need((args.out is not None) == (args.mode == "real"), "--out is required only in real mode")
    for root in (args.dual_stage, args.phase1_root):
        if root is not None:
            need(root.is_absolute() and root.resolve() == root and root.is_relative_to(USER), "support root outside same-owner a800 path")
    regs = REGISTERS if args.regis == "all" else (int(args.regis),)
    return run_real(core, args, regs)


if __name__ == "__main__":
    sys.exit(main())
