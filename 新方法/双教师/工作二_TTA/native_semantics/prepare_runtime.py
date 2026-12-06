#!/usr/bin/env python3
"""N7-A: prepare an exact private inference package; never execute asset code."""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT="648b7d78ad5c526a0b116969b449c13a1b3dfb03"
REVISION="04e013690070d405baf132c25825640fecf7091b"
REVIEW_SHA="be5fe6ad18b300fd6634c444bc5d22e156c24498ace02ae3fbeaf52efbe734ee"
AUDIT_SHA="8a6837bb37fe9498bb8420630edeab24823aa58313f3301ac43e614d169d577f"
ARCHIVE_SHA="3666780227b4e77276ac7fc001b4143cd07495d406b5bd4cd827dfd09f3e9916"
NATIVE_NAME="softgroup_ops.cpython-38-x86_64-linux-gnu.so"
NATIVE_SHA="65f4acefacb7db22e215bf75a3e242a9da891fb5a64139e82baf6b69ca581e89"
NATIVE_BYTES=13436472
TOKENIZER_SHA="67be02ae0d94112e9eb5e93321cbd7ecbd03f1167750f0f61b18851cc67cbec6"
BPE_SHA="924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
BPE_BYTES=1356917
SOURCE_SHA={
 "pcseg/models/vision_backbones_3d/spconv_unet_indoor.py":"cebfb8b3447c9ccc0865a58552b8ec40b0ebbbd14eb3a437565a7fc654307c9d",
 "pcseg/models/model_utils/unet_blocks.py":"422409e852933b617356a1ff47a74f3dcef6c96c0de21924909122b71fa9b164",
 "pcseg/utils/spconv_utils.py":"13e67ef905d7dc39a807b45be71b183fd9f00d1d1dd757da3eb2030a1c8cdc3e",
 "pcseg/models/adapter/vl_adapter.py":"c816aa0012a67bcb6560f50271440955ec2991769328b5c12ef376735cbc6fdb",
 "pcseg/models/model_utils/basic_block_1d.py":"1c530edf982b7673072f9ec8bb4a17f795a8f279f7187865d664ae12ea19f252",
 "pcseg/external_libs/softgroup_ops/ops/functions.py":"26b81cd45e530e992b3bfd8cc0677b82b8075708f65402e08afdd3455775d649",
 "pcseg/external_libs/softgroup_ops/ops/__init__.py":"c63e9dd04181b2544cab07a0a26cc3fde82cfc922250082a50b72add95bbb752",
 "tools/cfgs/scannet_models/zs/spconv_clip_caption_sparseunet16.yaml":"a32aae2861989f84bd03e6169e76bd25111ee4e1a6e676181c04caa09f794725",
}
OPS_SOURCE_SHA={
 "ops/src/softgroup_api.cpp":"81513a631d14891c502980f75e8dbd7a6c5dc1432bdf2cd232a02fdc3b4762bb",
 "ops/src/softgroup_ops.cpp":"da748b712d48c5d40ee20a12cb6a62e5a10281a4151197f8b14aaba65c6a6d42",
 "ops/src/voxelize/voxelize.cpp":"4ab5b7d62084739badfd0b85019f92b5e63e7f7885e5bc8b913b5f4df7d18889",
 "ops/src/voxelize/voxelize.cu":"0adc659618ca710fdca5428ddf831065136b94dd265f7cb2b9d25486fd45233c",
}
PATCHES={
 "pcseg/models/vision_backbones_3d/spconv_unet_indoor.py":(b"from ...utils import common_utils\n",b""),
 "pcseg/utils/spconv_utils.py":(b"try:\n    import spconv.pytorch as spconv\nexcept:\n    import spconv as spconv\n",b"import spconv.pytorch as spconv\n"),
}


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def inside(root,name):
    root=Path(root).resolve(); path=(root/name).resolve()
    require(root in path.parents,"path escapes root")
    return path


def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def package_inits():
    result={"clip_tokenizer/__init__.py"}
    for name in SOURCE_SHA:
        if not name.startswith("pcseg/"): continue
        parent=Path(name).parent
        while str(parent)!=".":
            result.add((parent/"__init__.py").as_posix()); parent=parent.parent
    return result-set(SOURCE_SHA)


def expected_files():
    return set(SOURCE_SHA)|package_inits()|{NATIVE_NAME,"clip_tokenizer/simple_tokenizer.py","clip_tokenizer/bpe_simple_vocab_16e6.txt.gz"}


def prepare(source,clip_source,bpe,native,out):
    source,clip_source,bpe,native,out=[Path(v).resolve() for v in (source,clip_source,bpe,native,out)]
    for root in (source,clip_source,bpe.parent,native.parent):
        require(out!=root and out not in root.parents and root not in out.parents,"runtime must be isolated")
    out.mkdir(parents=True,exist_ok=True); require(not any(out.iterdir()),"OUT nonempty; refuse overwrite")
    review_path=source.parent/"asset_review.json"; audit_path=source.parent/"asset_audit.json"
    require(sha(review_path)==REVIEW_SHA and sha(audit_path)==AUDIT_SHA,"source review/audit SHA mismatch")
    review=read_json(review_path)
    require(review["commit"]==COMMIT and review["hf_revision"]==REVISION and review["files"]["source.zip"]["sha256"]==ARCHIVE_SHA,"source identity mismatch")
    records={}
    def write(name,content,original,origin,change):
        path=inside(out,name); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream: stream.write(content)
        records[name]=dict(original_sha256=original,runtime_sha256=hashlib.sha256(content).hexdigest(),bytes=len(content),source_path=str(origin) if origin else None,change=change)
    for name,expected in SOURCE_SHA.items():
        path=inside(source,name)
        require(review["source"]["files"][name]["sha256"]==expected and sha(path)==expected,"source SHA mismatch: "+name)
        value=path.read_bytes(); change="unchanged"
        if name in PATCHES:
            old,new=PATCHES[name]; require(value.count(old)==1,"exact compatibility patch mismatch")
            value=value.replace(old,new); change="remove unused common_utils import" if "spconv_unet" in name else "pin spconv.pytorch import; remove legacy fallback"
        write(name,value,expected,path,change)
    for name in sorted(package_inits()):
        original=None; origin=None
        if name in review["source"]["files"]:
            origin=inside(source,name); original=review["source"]["files"][name]["sha256"]
            require(sha(origin)==original,"package initializer SHA mismatch")
        write(name,b"",original,origin,"empty private package initializer; avoid unrelated registries/editable imports")
    native_sources={}
    for rel,expected in OPS_SOURCE_SHA.items():
        name="pcseg/external_libs/softgroup_ops/"+rel
        require(sha(inside(source,name))==expected and sha(inside(native.parent,rel))==expected,"native adjacent source mismatch: "+rel)
        native_sources[rel]=expected
    require(native.name==NATIVE_NAME and native.stat().st_size==NATIVE_BYTES and sha(native)==NATIVE_SHA,"native binary identity mismatch")
    require(sha(native.parent/"ops/functions.py")==SOURCE_SHA["pcseg/external_libs/softgroup_ops/ops/functions.py"],"installed wrapper differs")
    write(NATIVE_NAME,native.read_bytes(),NATIVE_SHA,native,"copy verified installed CPython3.8 extension; no build provenance claim")
    tokenizer=clip_source/"simple_tokenizer.py"
    require(sha(tokenizer)==TOKENIZER_SHA,"vendored standard SimpleTokenizer identity mismatch")
    require(bpe.stat().st_size==BPE_BYTES and sha(bpe)==BPE_SHA,"standard BPE identity mismatch")
    write("clip_tokenizer/simple_tokenizer.py",tokenizer.read_bytes(),TOKENIZER_SHA,tokenizer,"unchanged tokenizer only; do not execute YOLOE clip.py")
    write("clip_tokenizer/bpe_simple_vocab_16e6.txt.gz",bpe.read_bytes(),BPE_SHA,bpe,"copy pinned local OpenAI-standard BPE; no download")
    require(set(records)==expected_files(),"runtime exact file set mismatch")
    result=dict(status="completed",source_commit=COMMIT,hf_revision=REVISION,archive_sha256=ARCHIVE_SHA,source_review_sha256=REVIEW_SHA,asset_audit_sha256=AUDIT_SHA,
        prepare_script_sha256=sha(__file__),files=records,native_source_comparison=native_sources,external_code_executed=False,compiled=False,
        tokenizer=dict(source="YOLOE fixed40cd vendored CLIP SimpleTokenizer + pinned N6 OpenCLIP standard BPE",script_sha256=TOKENIZER_SHA,bpe_sha256=BPE_SHA,bpe_bytes=BPE_BYTES,context_length=77),
        compatibility="clean on-disk pcseg packages; two import-only edits; official backbone/adapter/voxel math unchanged")
    with (out/"runtime_manifest.json").open("x",encoding="utf-8") as stream: json.dump(result,stream,indent=2,ensure_ascii=False)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir","clip-source-dir","bpe","native-library","out-dir"): parser.add_argument("--"+name,required=True)
    a=parser.parse_args(); result=prepare(a.source_dir,a.clip_source_dir,a.bpe,a.native_library,a.out_dir)
    print(json.dumps(dict(status=result["status"],files=len(result["files"]),executed=False)))


if __name__=="__main__": main()
