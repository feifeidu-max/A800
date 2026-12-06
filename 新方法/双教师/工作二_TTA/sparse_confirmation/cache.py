#!/usr/bin/env python3
"""Reuse the frozen source cache worker for 24 disjoint confirmation rooms."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REFERENCE_SHA = "ceccfd604b253e1b54502a3e6f5b47836d41fc114fea8a52b2ec5978b4a73ee9"
SELECTION_SHA = "fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def confirmation_plan(path, expected):
    if sha(path) != expected:
        raise ValueError("confirmation plan SHA mismatch")
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = plan["scenes"]
    support = plan["excluded_support_rooms"]
    locked = plan["excluded_locked_rooms"]
    selection = plan["excluded_selection_rooms"]
    rooms = [row["physical_room"] for row in rows]
    if not (plan["confirmation_role"] == "disjoint_from_selection"
            and plan["selection_plan_sha256"] == SELECTION_SHA
            and len(rows) == len(set(rooms)) == 24
            and len(support) == len(set(support)) == 191
            and len(locked) == len(set(locked)) == 7
            and len(selection) == len(set(selection)) == 12
            and not set(rooms).intersection(support + locked + selection)
            and plan["labels_read"] is False
            and plan["selection_used_labels"] is False
            and plan["selection_used_predictions"] is False):
        raise ValueError("confirmation room exclusion contract")
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reference-worker", required=True)
    parser.add_argument("--reference-worker-sha256", required=True)
    parser.add_argument("--scene-plan", required=True)
    parser.add_argument("--scene-plan-sha256", required=True)
    args, _ = parser.parse_known_args(argv)
    if args.reference_worker_sha256 != REFERENCE_SHA or sha(args.reference_worker) != REFERENCE_SHA:
        raise ValueError("frozen reference cache worker changed")
    confirmation_plan(args.scene_plan, args.scene_plan_sha256)
    spec = importlib.util.spec_from_file_location("_confirmation_frozen_cache", args.reference_worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PLAN_SHA = args.scene_plan_sha256
    module.SCENES = 24
    module.__file__ = str(Path(__file__).resolve())
    original_execute = module.execute
    def execute_bound(*values, **options):
        if sha(args.reference_worker) != REFERENCE_SHA:
            raise ValueError("reference worker changed before extraction")
        result = original_execute(*values, **options)
        if sha(args.reference_worker) != REFERENCE_SHA:
            raise ValueError("reference worker changed during extraction")
        return result
    module.execute = execute_bound
    forwarded = list(sys.argv[1:] if argv is None else argv)
    for option in ("--reference-worker", "--reference-worker-sha256"):
        index = forwarded.index(option)
        del forwarded[index:index + 2]
    return module.main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
