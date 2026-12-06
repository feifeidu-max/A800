"""Create a controlled inference config for ScanNet200 5-shot regis1.

The sealed 2026-11-09 registry points sc200_k5_r1 at the student's training
config, whose ``data.test`` entry is the ``ScanNet200Dataset_TEST_vis`` variant.
The audited geometry-only extractor accepts only ``ScanNet200Dataset_TEST`` with
``test_mode=True`` and the fixed test_cfg, which is what the 2026-11-08 chain
used for regis2-5 via hand-patched cfg_regisN.py files.

This script copies the registered config verbatim and replaces ONLY the
top-level ``test=dict(...)`` entry inside ``data`` with the block taken from the
already-audited cfg_regis2.py. Every other byte is preserved. It then verifies
by importing both configs that all other top-level keys and all other ``data``
keys are unchanged.
"""
import hashlib
import json
import sys
from pathlib import Path

SRC = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/source_v1/sc200_k5_r1_config.py")
AUDITED = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis2_validation_20261108/source_v1/cfg_regis2.py")
OUT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_anchor_readout_20261111_v1/source_v1/sc200_k5_r1_config.py")


def find_block(text, start_index):
    """Return (start, end) of a call block beginning at 'test=dict(' style text."""
    depth, i = 0, start_index
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return start_index, i + 1
        elif ch == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
        elif ch in "'\"":
            quote = ch
            i += 1
            while i < len(text) and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
        i += 1
    raise SystemExit("unbalanced block")


def test_entry(text):
    """Locate the top-level data['test'] entry inside the source text."""
    marker = "\n    test=dict("
    index = text.index(marker)
    start = index + len("\n    ")
    return find_block(text, start)


def load_namespace(path):
    namespace = {}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace


def main():
    src_text = SRC.read_text(encoding="utf-8")
    audited_text = AUDITED.read_text(encoding="utf-8")
    src_start, src_end = test_entry(src_text)
    aud_start, aud_end = test_entry(audited_text)
    audited_block = audited_text[aud_start:aud_end]
    patched = src_text[:src_start] + audited_block + src_text[src_end:]

    if OUT.exists():
        if OUT.read_text(encoding="utf-8") != patched:
            raise SystemExit("existing output differs from regenerated content: %s" % OUT)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(patched, encoding="utf-8")

    before = load_namespace(SRC)
    after = load_namespace(OUT)
    audited = load_namespace(AUDITED)

    if after["data"]["test"] != audited["data"]["test"]:
        raise SystemExit("patched data.test differs from audited recipe")
    for key in ("train", "val"):
        if after["data"][key] != before["data"][key]:
            raise SystemExit("data.%s changed unexpectedly" % key)
    if set(after) - {"data"} != set(before) - {"data"}:
        raise SystemExit("top-level key set changed")
    for key in set(before) - {"data"}:
        if after[key] != before[key]:
            raise SystemExit("top-level key changed: %s" % key)
    if after["data"]["test"]["type"] != "ScanNet200Dataset_TEST" or not after["data"]["test"]["test_mode"]:
        raise SystemExit("patched test recipe is not the audited one")

    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    record = dict(config_path=str(OUT), config_sha256=digest,
                  derived_from=str(SRC), derived_from_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
                  test_block_from=str(AUDITED),
                  change="replaced only data['test'] with the audited geometry-only recipe",
                  save_path=str(after["save_path"]))
    print(json.dumps(record, indent=2))
    (OUT.parent / "config_override_record.json").write_text(json.dumps(record, indent=2, sort_keys=True),
                                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
