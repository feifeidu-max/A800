"""Create the stage manifest with code and upstream SHAs. Run once per code version."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/chencen005/users/duqifei/work2_anchor_readout_20261111_v1")
UPSTREAM = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109")
CODE = ["code_v1/ctx.py", "code_v1/dump.py", "code_v1/branches.py", "code_v1/anchors.py",
        "code_v1/fit.py", "code_v1/predict.py", "code_v1/evaluate.py", "code_v1/test_parity.py"]


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    upstream = json.loads((UPSTREAM / "plans_v1/manifest.json").read_text())
    overrides = ROOT / "plans_v1/source_overrides.json"
    manifest = dict(
        schema_version=1,
        root=str(ROOT),
        upstream_root=str(UPSTREAM),
        upstream_manifest_sha256=sha(UPSTREAM / "plans_v1/manifest.json"),
        upstream_ledger_sha256=upstream["ledger_sha256"],
        dev_scene_lists_sha256=sha(ROOT / "plans_v1/dev_scene_lists.json"),
        variants_stage1_sha256=sha(ROOT / "plans_v1/variants_stage1.json"),
        variants_stage2_sha256=sha(ROOT / "plans_v1/variants_stage2.json"),
        source_overrides_sha256=sha(overrides),
        code={name: sha(ROOT / name) for name in CODE},
        created_by="stage0-manifest-builder",
        note="read-only chain to the sealed 2026-11-09 ledger; new runs are fresh and never overwrite sealed inputs",
    )
    out = ROOT / "plans_v1/manifest.json"
    if out.exists():
        raise SystemExit("manifest already exists: %s" % out)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print("manifest", sha(out))
    for name, digest in manifest["code"].items():
        print(" ", name, digest[:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
