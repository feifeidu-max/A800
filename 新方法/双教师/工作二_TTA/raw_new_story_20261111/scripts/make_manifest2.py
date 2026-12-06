"""Build the immutable run manifest for the decision-repair stage 1.

Binds the upstream source ledger, the frozen scene lists, the variant spec and
every code file by SHA-256. Refuses to overwrite an existing manifest.
"""
import hashlib
import json
import sys
from pathlib import Path

LEDGER = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/plans_v1/source_ledger.json")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    target = root / "plans_v2" / "manifest.json"
    if target.exists():
        raise SystemExit("REFUSE existing manifest: %s" % target)
    code = {}
    for path in sorted((root / "code_v2").glob("*.py")):
        code["code_v2/" + path.name] = sha(path)
    if not code:
        raise SystemExit("no code files found")
    value = dict(
        schema_version=1,
        root=str(root),
        note="work2 decision-repair stage 1: CPU readout attribution on frozen D12 dumps",
        ledger_path=str(LEDGER),
        ledger_sha256=sha(LEDGER),
        dev_scene_lists_sha256=sha(root / "plans_v2" / "dev_scene_lists.json"),
        spec_sha256=sha(root / "plans_v2" / "spec_stage1.json"),
        code=code,
    )
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(sha(target))
    for name, digest in code.items():
        print("code", name, digest[:12])


if __name__ == "__main__":
    main()
