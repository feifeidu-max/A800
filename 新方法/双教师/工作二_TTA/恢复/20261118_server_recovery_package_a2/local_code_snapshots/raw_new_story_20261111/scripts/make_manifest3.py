"""Build the immutable stage-2 manifest (decision-repair gate)."""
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
    target = root / "plans_v3" / "manifest.json"
    if target.exists():
        raise SystemExit("REFUSE existing manifest: %s" % target)
    code = {}
    for folder in ("code_v2", "code_v3"):
        for path in sorted((root / folder).glob("*.py")):
            code[folder + "/" + path.name] = sha(path)
    if not code:
        raise SystemExit("no code files found")
    value = dict(
        schema_version=1,
        root=str(root),
        note="work2 decision-repair stage 2: perturbation-stability gate on frozen D12 dumps",
        ledger_path=str(LEDGER),
        ledger_sha256=sha(LEDGER),
        dev_scene_lists_sha256=sha(root / "plans_v3" / "dev_scene_lists.json"),
        spec_sha256=sha(root / "plans_v3" / "spec_stage2.json"),
        code=code,
    )
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(sha(target))


if __name__ == "__main__":
    main()
