#!/usr/bin/env python3
"""Prepare a new hash-verified inference copy; never imports downloaded code."""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT="25f4fd9675479f3c951e830771595855ff7ed466"
ARCHIVE_SHA="f223675757d82c2b85c47815e84039be1d8be64c7f6c5f8b32240910b9b8a3b7"
RECEIPT_SHA="be350f87cdc205b1d0f73c758f82f2fd99d8c01ad652a9276d157209cb95a342"
SOURCE_SHA={
 "pc_sam/__init__.py":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
 "pc_sam/model/__init__.py":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
 "pc_sam/model/common.py":"d535745f1f38fa8ffded6abbed9ac2742bb0a78e2352e2f01421dd8e92f63c0c",
 "pc_sam/model/pc_encoder.py":"9fd45c4634e78dd8c472e340cf288067a8939ad2cc5b7a641d36023dee27e521",
 "pc_sam/model/prompt_encoder.py":"a29d6499f01c5739fb549be1db54ede3adad4b5921992c8ee50ed9738bc6ca79",
 "pc_sam/model/mask_decoder.py":"8aeb133834d13135e9146618106a7f79a85bc7de2005790833c8cc4ba69f8052",
 "pc_sam/model/transformer.py":"63e548257d47e8c749c61ce6f3648a06cd403c852db2dc4a6bb63d3c1ffaaaea",
 "pc_sam/model/pc_sam.py":"63c68427b89e2f06f9ced218b295ad1c90e51059caf136468139def9a4be931d",
 "configs/model/default.yaml":"49423fa7f8450b51351495a36b358a28466470f20b4a5dc397ba828d23020ebc",
}
PATCHED_SHA={
 "pc_sam/model/common.py":"e9a819f8e63d4a1c8716bb63b51657054e44e6d98a20e59cf0435ba97b4fa216",
 "pc_sam/model/pc_encoder.py":"ad4e6f0c105c644f26ee75dce1f7899cc85039315c99ad198debd1d9a1b6514b",
 "pc_sam/model/prompt_encoder.py":"f1cdfc1505f5f7b7e156b434f5cc8eb31c5b8da13c56e83d154ada64f12f1c8e",
}
RUNTIME_SHA=dict(SOURCE_SHA,**PATCHED_SHA)


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def inside(root,name):
    root=Path(root).resolve(); p=(root/name).resolve()
    require(root in p.parents,"path escapes root")
    return p


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(source,out):
    source,out=Path(source).resolve(),Path(out).resolve()
    require(source!=out and source not in out.parents and out not in source.parents,"runtime must be isolated from official source")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; refuse overwrite")
    receipt=inside(source,"source_receipt.json")
    require(sha(receipt)==RECEIPT_SHA,"official source receipt SHA mismatch")
    meta=read_json(receipt)
    require(meta["commit"]==COMMIT and meta["archive_sha256"]==ARCHIVE_SHA and meta["executed"] is False,"official source identity mismatch")
    for name,entry in meta["files"].items():
        require(sha(inside(source,name))==entry["sha256"],"official text changed: "+name)
    records={}
    for name,expected in SOURCE_SHA.items():
        original=inside(source,name); require(sha(original)==expected,"inference source mismatch")
        value=original.read_bytes()
        if name in PATCHED_SHA: value=b"from __future__ import annotations\n"+value
        digest=hashlib.sha256(value).hexdigest(); require(digest==RUNTIME_SHA[name],"unexpected compatibility edit")
        dest=out/name; dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f: f.write(value)
        records[name]=dict(original_sha256=expected,runtime_sha256=digest,change="prepend future annotations only" if name in PATCHED_SHA else "unchanged")
    manifest=dict(status="completed",source_commit=COMMIT,archive_sha256=ARCHIVE_SHA,source_receipt_sha256=RECEIPT_SHA,
                  executed=False,compatibility="three future-annotations prefixes; no numeric/model changes",
                  source_dir=str(source),files=records,prepare_script_sha256=sha(__file__))
    with (out/"runtime_manifest.json").open("x",encoding="utf-8") as f: json.dump(manifest,f,indent=2)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--source-dir",required=True); p.add_argument("--out-dir",required=True)
    a=p.parse_args(); result=prepare(a.source_dir,a.out_dir)
    print(json.dumps(dict(status=result["status"],files=len(result["files"]),executed=False)))


if __name__=="__main__": main()
