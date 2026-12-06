#!/usr/bin/env python3
"""Create a new fixed YOLOE runtime with exactly four reviewed IO/security patches.
No imports of downloaded code, checkpoint loading, installation, or model execution.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import zipfile

COMMIT = "40cd606cabdbe2b566d6f14a6b162c89206e9a1b"
ZIP_SHA = "bec9d01917b2b96764b84c1338a4e72604e3890acecf9005ebc22c485d9951db"
TOKENIZER = "third_party/CLIP/clip/bpe_simple_vocab_16e6.txt.gz"
TOKENIZER_SHA = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
ORIGINAL = {
    "ultralytics/utils/__init__.py": "fca52a5db29c160375d7f64b1aba50b8f34e7526c81a1baffc804650fc3d8d7d",
    "ultralytics/nn/tasks.py": "011c6eec5648064767d3210754054fb31e18e2ef403dd9c32a3df520ccb308c7",
    "ultralytics/nn/text_model.py": "b1b003582c543449b606220ab0c524e6c3fec80281e236786887b3d9d89ddfdd",
    "third_party/ml-mobileclip/mobileclip/__init__.py": "1e36a5dd9bb1dd291cba40116ced611fc3598b44a3536e4c9859e3a0e3cc2e39",
}
MAIN_LOADER = '''def torch_safe_load(weight, safe_only=False):
    """Only the hash-audited official nn.Module checkpoint; no download or retry."""
    import hashlib
    import os
    from pathlib import Path
    expected = os.environ.get("N6_YOLOE_PATH")
    if safe_only or not expected or "://" in str(weight):
        raise ValueError("N6 fixed checkpoint loader: unsupported path/mode")
    path = Path(expected).resolve()
    if not Path(expected).is_absolute() or Path(weight).resolve() != path or not path.is_file():
        raise ValueError("N6 fixed checkpoint path missing/mismatch")
    if path.stat().st_size != 27803986:
        raise ValueError("N6 checkpoint size mismatch")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8388608), b""):
            h.update(block)
    if h.hexdigest() != "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3":
        raise ValueError("N6 checkpoint SHA mismatch")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if type(ckpt) is not dict or not isinstance(ckpt.get("model"), torch.nn.Module):
        raise ValueError("N6 audited nn.Module checkpoint schema mismatch")
    return ckpt, str(path)
'''
TEXT_OLD = '''        config = self.config_size_map[size]
        self.model = mobileclip.create_model_and_transforms(f'mobileclip_{config}', pretrained=f'mobileclip_{size}.pt', device=device)[0]'''
TEXT_NEW = '''        import hashlib
        import os
        from pathlib import Path
        if size != "blt" or not os.environ.get("N6_MOBILECLIP_PATH"):
            raise ValueError("N6 requires fixed mobileclip:blt and local text weights")
        config = "b"
        path = Path(os.environ["N6_MOBILECLIP_PATH"])
        if not path.is_absolute() or not path.is_file() or path.stat().st_size != 599214572:
            raise ValueError("N6 text checkpoint missing/path/size mismatch")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8388608), b""):
                h.update(block)
        if h.hexdigest() != "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a":
            raise ValueError("N6 text checkpoint SHA mismatch")
        self.model = mobileclip.create_model_and_transforms(f'mobileclip_{config}', pretrained=str(path.resolve()), device=device)[0]'''
APPLE_OLD = '''        chkpt = torch.load(pretrained)
        model.load_state_dict(chkpt)'''
APPLE_NEW = '''        chkpt = torch.load(pretrained, map_location="cpu", weights_only=True)
        if not isinstance(chkpt, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in chkpt.items()):
            raise ValueError("N6 text checkpoint must be a tensor state dictionary")
        if set(chkpt) != set(model.state_dict()):
            raise ValueError("N6 text checkpoint state keys differ")
        model.load_state_dict(chkpt, strict=True)'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8388608), b""):
            h.update(block)
    return h.hexdigest()


def replace_once(text, old, new):
    require(text.count(old) == 1, "reviewed patch anchor missing/duplicated")
    return text.replace(old, new, 1)


def patch_source(name, data):
    require(hashlib.sha256(data).hexdigest() == ORIGINAL[name], "reviewed source SHA mismatch: " + name)
    text = data.decode("utf-8")
    if name == "ultralytics/utils/__init__.py":
        text = replace_once(text, "torch.load = torch_load\ntorch.save = torch_save", "# N6: global torch IO monkeypatch disabled.")
    elif name == "ultralytics/nn/tasks.py":
        tree = ast.parse(text)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "torch_safe_load"]
        require(len(nodes) == 1, "torch_safe_load function ambiguous")
        node = nodes[0]; lines = text.splitlines(keepends=True)
        text = "".join(lines[:node.lineno - 1]) + MAIN_LOADER + "".join(lines[node.end_lineno:])
    elif name == "ultralytics/nn/text_model.py":
        text = replace_once(text, TEXT_OLD, TEXT_NEW)
    else:
        text = replace_once(text, APPLE_OLD, APPLE_NEW)
    ast.parse(text)
    return text.encode("utf-8")


def prepare(source, archive_path, out):
    require(sha(archive_path) == ZIP_SHA, "official source ZIP SHA mismatch")
    require(source != out and source not in out.parents and out not in source.parents, "runtime must be a new separate copy")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "runtime output nonempty")
    source_files, runtime_files, patches = {}, {}, {}
    prefix = "yoloe-" + COMMIT + "/"
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate ZIP member")
        for path in sorted(source.rglob("*")):
            require(not path.is_symlink(), "source symlink forbidden")
            if not path.is_file():
                continue
            relative = path.relative_to(source).as_posix()
            require(relative != "runtime_manifest.json" and path.suffix not in (".pyc", ".pyo"), "unexpected generated source artifact")
            data = path.read_bytes(); member = archive.getinfo(prefix + relative)
            require(member.file_size <= 16777216 and not stat.S_ISLNK(member.external_attr >> 16), "unsupported source member")
            require(data == archive.read(member), "source copy differs from official ZIP: " + relative)
            original_hash = hashlib.sha256(data).hexdigest(); source_files[relative] = original_hash
            if relative in ORIGINAL:
                data = patch_source(relative, data)
                patches[relative] = dict(before_sha256=original_hash, after_sha256=hashlib.sha256(data).hexdigest())
            dest = out / relative; dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
            runtime_files[relative] = hashlib.sha256(data).hexdigest()
        require(set(patches) == set(ORIGINAL), "missing reviewed patch target")
        member = archive.getinfo(prefix + TOKENIZER)
        require(member.file_size == 1356917 and not stat.S_ISLNK(member.external_attr >> 16), "tokenizer resource size/type")
        resource = archive.read(member)
        require(hashlib.sha256(resource).hexdigest() == TOKENIZER_SHA, "tokenizer resource SHA mismatch")
        dest = out / TOKENIZER; dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(resource)
        runtime_files[TOKENIZER] = TOKENIZER_SHA
    for relative, digest in source_files.items():
        require(sha(source / relative) == digest, "original source changed during preparation")
    manifest = dict(status="completed", source_commit=COMMIT, source_zip_sha256=ZIP_SHA, source_files=source_files,
                    runtime_files=runtime_files, patches=patches, tokenizer=dict(path=TOKENIZER, bytes=1356917, sha256=TOKENIZER_SHA),
                    prepare_source_sha256=sha(Path(__file__).resolve()), external_code_executed=False, checkpoints_loaded=False,
                    scope="four reviewed IO/security patches only; model math unchanged")
    with (out / "runtime_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "source-zip", "out-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    result = prepare(*(Path(v).resolve() for v in (args.source_dir, args.source_zip, args.out_dir)))
    print(json.dumps(dict(status=result["status"], files=len(result["runtime_files"]), patches=list(result["patches"]))))


if __name__ == "__main__":
    main()
