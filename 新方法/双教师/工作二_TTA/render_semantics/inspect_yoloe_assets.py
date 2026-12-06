#!/usr/bin/env python3
"""Bounded text extraction and pickle opcode inspection. Never unpickle/import assets."""
import argparse
import ast
import collections
import gzip
import io
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickletools
import re
import stat
import time
import zipfile

COMMIT = "40cd606cabdbe2b566d6f14a6b162c89206e9a1b"
REVISION = "b584da188a198a2e6aa0e013d3fef6d55b212603"
FIXED = {
    "yoloe-11s-seg.pt": (27803986, "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"),
    "mobileclip_blt.pt": (599214572, "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a"),
    "source.zip": (22937829, "bec9d01917b2b96764b84c1338a4e72604e3890acecf9005ebc22c485d9951db"),
    "hf_metadata.json": (6859, "91f350800341a8012d34e370a52c7efc5dfd784c208af17bd0a377e4d4d6dfec"),
}
SUFFIXES = {".py", ".pyi", ".toml", ".cfg", ".ini", ".in", ".txt", ".md", ".rst", ".json", ".yaml", ".yml", ".sh", ".bash", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".cmake"}
NAMES = {"LICENSE", "LICENSE_weights_data", "LICENSE_model", "NOTICE", "COPYING", "MANIFEST.in", "Makefile", "Dockerfile", ".gitignore", ".gitmodules", ".gitattributes"}
MAX_TEXT = 8 * 1024 * 1024
MAX_TOTAL = 128 * 1024 * 1024
MAX_PKL = 16 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def safe_members(archive, root=None, allow_recorded_symlinks=False):
    members, seen, expanded = archive.infolist(), set(), 0
    require(len(members) <= 15000, "Archive member count exceeded")
    for item in members:
        name = item.filename
        require("\\" not in name and ":" not in name and "\x00" not in name, "Unsafe member characters")
        path = PurePosixPath(name)
        require(path.parts and not path.is_absolute() and ".." not in path.parts and name.rstrip("/") == str(path), "Unsafe member path")
        if root is not None:
            require(path.parts[0] == root, "Unexpected archive commit prefix")
        require(all(part.rstrip(" .") == part and not re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", part) for part in path.parts), "Unsafe path component")
        lowered = name.rstrip("/").casefold()
        require(lowered not in seen, "Duplicate archive member")
        seen.add(lowered)
        kind = stat.S_IFMT(item.external_attr >> 16)
        require(kind in (0, stat.S_IFREG, stat.S_IFDIR) or (allow_recorded_symlinks and kind == stat.S_IFLNK), "Archive symlink or special member")
        require(not (item.flag_bits & 1), "Encrypted archive entry")
        expanded += item.file_size
    return members, expanded


def extract_text(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=False)
    files, skipped, links, total = {}, [], [], 0
    with zipfile.ZipFile(archive_path) as archive:
        entries, expanded = safe_members(archive, "yoloe-" + COMMIT, allow_recorded_symlinks=True)
        require(expanded <= 256 * 1024 * 1024, "Source archive expanded size exceeded")
        for item in entries:
            if item.is_dir():
                continue
            relative = PurePosixPath(*PurePosixPath(item.filename).parts[1:])
            require(relative.parts, "Source file without relative path")
            if stat.S_ISLNK(item.external_attr >> 16):
                require(item.file_size <= 4096, "Symlink target text bound")
                links.append(dict(path=str(relative), target_text=archive.read(item).decode("utf-8"), action="skipped; never created or followed"))
                continue
            if relative.suffix.lower() not in SUFFIXES and relative.name not in NAMES and not relative.name.startswith("LICENSE"):
                skipped.append(dict(path=str(relative), bytes=item.file_size))
                continue
            require(item.file_size <= MAX_TEXT, "Text member too large")
            total += item.file_size
            require(total <= MAX_TOTAL, "Total text size exceeded")
            content = archive.read(item)
            content.decode("utf-8")
            require(b"\x00" not in content, "Claimed text contains NUL")
            path = destination.joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)
            files[str(relative)] = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    return dict(source_dir=str(destination), archive_root="yoloe-"+COMMIT, text_files=len(files), text_bytes=total,
                files=files, skipped_nontext=skipped, skipped_symlinks=links)


class Symbol:
    """Only an inert opcode-analysis token; never resolves or calls a global."""
    def __init__(self, kind, value=None):
        self.kind, self.value = kind, value


def short(value):
    if isinstance(value, Symbol):
        return dict(kind=value.kind, value=value.value)
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(type(value))


def scan_pickle(path):
    with zipfile.ZipFile(path) as archive:
        entries, expanded = safe_members(archive)
        candidates = [item for item in entries if PurePosixPath(item.filename).name == "data.pkl"]
        require(len(candidates) == 1, "Expected exactly one torch archive data.pkl")
        entry = candidates[0]
        require(entry.file_size <= MAX_PKL and entry.compress_size <= MAX_PKL, "Pickle member bound exceeded")
        data = archive.read(entry)
    ops = list(pickletools.genops(data))
    require(len(ops) <= 1000000 and ops and ops[-1][0].name == "STOP", "Pickle operation count/STOP contract")
    counts = collections.Counter(op.name for op, arg, pos in ops)
    globals_, reductions, constructions, metadata = [], collections.Counter(), collections.Counter(), []
    stack, memo, mark = [], {}, object()
    unresolved, max_stack = 0, 0
    recent = collections.deque(maxlen=8)
    scalar_names = {"NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
    def popmark():
        index = len(stack)-1
        while index >= 0 and stack[index] is not mark:
            index -= 1
        require(index >= 0, "Unmatched pickle mark")
        values = stack[index+1:]
        del stack[index:]
        return values
    def label(value):
        if isinstance(value, Symbol) and value.kind == "global":
            return value.value
        return "unresolved:" + json.dumps(short(value), sort_keys=True)
    for index, (op, arg, pos) in enumerate(ops):
        name = op.name
        if name in ("PROTO", "FRAME"):
            pass
        elif name == "MARK":
            stack.append(mark)
        elif name in scalar_names:
            value = None if name == "NONE" else True if name == "NEWTRUE" else False if name == "NEWFALSE" else arg
            stack.append(Symbol("bytes", len(value)) if isinstance(value, (bytes, bytearray)) else value)
        elif name == "GLOBAL":
            module, member = arg.split(" ", 1)
            qualified = module + "." + member
            globals_.append(dict(opcode=name, position=pos, module=module, name=member, qualified=qualified))
            stack.append(Symbol("global", qualified))
        elif name == "STACK_GLOBAL":
            member, module = stack.pop(), stack.pop()
            if isinstance(module, str) and isinstance(member, str):
                qualified = module + "." + member
            else:
                unresolved += 1
                qualified = "unresolved_stack_global"
            globals_.append(dict(opcode=name, position=pos, module=short(module), name=short(member), qualified=qualified))
            stack.append(Symbol("global", qualified))
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            require(int(arg) in memo, "Unknown memo reference")
            stack.append(memo[int(arg)])
        elif name in ("EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_DICT", "EMPTY_SET"):
            stack.append(Symbol(name.lower()))
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            size = int(name[-1]); del stack[-size:]; stack.append(Symbol("tuple", size))
        elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
            values = popmark(); stack.append(Symbol(name.lower(), len(values)))
        elif name == "APPEND":
            stack.pop()
        elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
            popmark()
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            if isinstance(key, str) and key in ("text_model", "version", "task", "model"):
                metadata.append(dict(key=key, value=short(value), position=pos, evidence="static SETITEM stack literals/tokens; no object construction"))
        elif name == "REDUCE":
            args, callable_ = stack.pop(), stack.pop()
            target = label(callable_)
            reductions[target] += 1
            if target.startswith("unresolved:"):
                unresolved += 1
            stack.append(Symbol("reduce_result", target))
        elif name in ("NEWOBJ", "NEWOBJ_EX"):
            if name == "NEWOBJ_EX":
                stack.pop()
            stack.pop()
            cls = stack.pop()
            target = label(cls)
            constructions[target] += 1
            stack.append(Symbol("object", target))
        elif name == "BUILD":
            stack.pop()
        elif name == "BINPERSID":
            stack.pop(); stack.append(Symbol("persistent_storage_reference"))
        elif name == "PERSID":
            stack.append(Symbol("persistent_reference", str(arg)[:200]))
        elif name == "POP":
            stack.pop()
        elif name == "POP_MARK":
            popmark()
        elif name == "DUP":
            stack.append(stack[-1])
        elif name == "STOP":
            require(len(stack) == 1, "Unexpected final abstract stack")
        else:
            raise ValueError("Unsupported opcode for exact static stack tracking: " + name)
        require(len(memo) <= 200000 and len(stack) <= 100000, "Static analysis memory bound exceeded")
        max_stack = max(max_stack, len(stack))
        if isinstance(arg, str) and arg == "text_model":
            context = [(item[0].name, short(item[1]), item[2]) for item in ops[max(0,index-2):index+9]]
            metadata.append(dict(key="text_model", position=pos, evidence="literal opcode neighborhood", operations=context))
        recent.append((name, short(arg), pos))
    require(unresolved == 0, "Unresolved static callable/global; stop before any runtime load")
    unique = sorted({entry["qualified"] for entry in globals_})
    suspicious = [name for name in unique if name.startswith(("os.", "posix.", "nt.", "subprocess.", "socket.", "importlib.", "ctypes.")) or name in ("builtins.eval", "builtins.exec", "builtins.compile", "builtins.__import__", "__builtin__.eval", "__builtin__.exec")]
    return dict(data_pickle_member=entry.filename, data_pickle_bytes=len(data), data_pickle_sha256=hashlib.sha256(data).hexdigest(),
                archive_members=len(entries), archive_expanded_bytes=expanded, opcode_counts=dict(counts),
                global_references=globals_, unique_globals=unique, reduce_callable_counts=dict(reductions),
                constructed_class_counts=dict(constructions), static_metadata=metadata,
                unresolved_callables_or_globals=unresolved, max_abstract_stack=max_stack, suspicious_global_names=suspicious,
                unpickled=False, torch_loaded=False, scope="Static opcodes only; inert tokens replace objects/callables/storage. Not a sandbox proof or runtime load test.")


def source_review(root, report):
    """Append bounded, independently inspected entry-point facts; execute no asset code."""
    source = root / "source_40cd_v1"
    scan = report["checkpoint_scans"]["yoloe-11s-seg.pt"]
    custom = [name for name in scan["unique_globals"] if name.startswith("ultralytics.")]
    mapping = {}
    for module in sorted({name.rsplit(".", 1)[0] for name in custom}):
        relative = module.replace(".", "/") + ".py"
        path = source / relative
        require(digest(path) == report["source"]["files"][relative]["sha256"], "Reviewed source identity changed")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        for qualified in custom:
            if qualified.rsplit(".", 1)[0] != module:
                continue
            node = classes[qualified.rsplit(".", 1)[1]]
            hooks = [item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in ("__new__", "__setstate__", "__reduce__", "__reduce_ex__")]
            require(not hooks, "Unexpected class-specific pickle hook")
            mapping[qualified] = dict(source=relative, source_sha256=digest(path), line=node.lineno, end_line=node.end_lineno, custom_pickle_hooks=hooks)
    bpe_member = "yoloe-" + COMMIT + "/third_party/CLIP/clip/bpe_simple_vocab_16e6.txt.gz"
    with zipfile.ZipFile(root / "source.zip") as archive:
        item = archive.getinfo(bpe_member)
        require(item.file_size == 1356917 and not stat.S_ISLNK(item.external_attr >> 16), "BPE member identity")
        compressed = archive.read(item)
    require(hashlib.sha256(compressed).hexdigest() == "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a", "BPE gzip SHA")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        text = stream.read(16*1024*1024 + 1)
    require(len(text) == 3194984, "BPE expanded text limit/size")
    text.decode("utf-8")
    patches = {
        "ultralytics/utils/__init__.py": dict(original_sha256="fca52a5db29c160375d7f64b1aba50b8f34e7526c81a1baffc804650fc3d8d7d", lines=[1311, 1312],
            change="新runtime副本仅取消torch.load/save的两行全局替换；原件保留。"),
        "ultralytics/nn/tasks.py": dict(original_sha256="011c6eec5648064767d3210754054fb31e18e2ef403dd9c32a3df520ccb308c7", function="torch_safe_load", lines=[892, 973],
            change="专用loader只接受固定绝对主权重路径/大小/SHA，显式CPU weights_only=False；保留(ckpt,path)返回，删除下载/auto-pip/回退。该例外不适用于任何其他pickle。"),
        "ultralytics/nn/text_model.py": dict(original_sha256="b1b003582c543449b606220ab0c524e6c3fec80281e236786887b3d9d89ddfdd", function="MobileCLIP.__init__", lines=[47, 54],
            change="只允许blt/b映射，pretrained改为必填私有环境路径N6_MOBILECLIP_PATH并核Apple固定大小/SHA；缺失停止。"),
        "third_party/ml-mobileclip/mobileclip/__init__.py": dict(original_sha256="1e36a5dd9bb1dd291cba40116ced611fc3598b44a3536e4c9859e3a0e3cc2e39", function="create_model_and_transforms", lines=[72, 75],
            change="Apple加载显式map_location=cpu,weights_only=True，load_state_dict strict=True；不做非受限回退；模型构造/重参数化保持。"),
    }
    for relative, row in patches.items():
        require(digest(source / relative) == row["original_sha256"], "Patch base changed")
    a = report["checkpoint_scans"]["mobileclip_blt.pt"]
    require(set(a["unique_globals"]) == {"collections.OrderedDict", "torch.FloatStorage", "torch.LongStorage", "torch._utils._rebuild_tensor_v2"} and not a["constructed_class_counts"], "Apple tensor-only opcode expectation")
    report["entry_review"] = dict(
        status="只读静态审查完成；可准备固定资产的私有离线加载，尚未执行加载或模型",
        source_safety_blockers_found=0,
        runtime_conditions_pending=["完成四处最小runtime副本修改并冻结新SHA", "补齐CLIP同目录BPE.gz和私有依赖", "加载前再次核固定权重/源码/依赖清单，失败直接停止"],
        custom_module_class_count=len(mapping), custom_module_definitions=mapping,
        checkpoint_text_model=dict(value="mobileclip:blt", occurrences=2, first_value_opcode_position=170571, memo_index=14466,
            evidence="第一处BINUNICODE字面值，第二处LONG_BINGET14466；仅静态opcode证据"),
        yoloe_loading_scope="确切HF-LFS核验主权重是Module pickle；35 globals/18固定fork类，无额外危险全局名。静态扫描不证明任意pickle安全。",
        apple_loading_scope="当前仅4标准张量/OrderedDict globals及313次tensor rebuild，适合后续CPU weights_only=True尝试；未执行，失败不回退。",
        minimal_entry_chain=["YOLOE(local_checkpoint)", "YOLOEModel.get_text_pe(full57)", "build_text_model(mobileclip:blt)", "MobileCLIP-B local checkpoint and ViT-B-16 local BPE tokenizer", "set_classes(full57,embeddings)", "SegmentationPredictor.predict(local image); post-NMS binary masks"],
        dependencies=dict(
            recommendations={"timm": "0.9.5", "open-clip-torch": "2.20.0"},
            recommendation_scope="timm0.9.5是vendored requirements精确pin，不存在硬版本assert；新版本兼容性未测试。open_clip2.20是满足>=2.20的保守候选，不是已实测组合。",
            fixed_vendored=["third_party/CLIP/clip", "third_party/ml-mobileclip/mobileclip"],
            required_import_packages=["torch", "torchvision", "numpy", "opencv-python", "matplotlib", "Pillow", "PyYAML", "requests", "scipy", "tqdm", "psutil", "packaging", "pandas", "huggingface-hub", "ftfy", "regex", "timm", "open-clip-torch"],
            open_clip_220_metadata_extra_requirements=["sentencepiece", "protobuf<4"],
            not_required_for_selected_path=["transformers", "thop (optional ImportError caught)", "seaborn plotting", "supervision demo visualization", "apex", "sam2", "lvis/COCO evaluation"],
            environment_probe_performed=False,
            installation_scope="仅私有target补缺，no-deps/no-index本地轮子；不改系统或pointcept的torch/torchvision/numpy。缺包状态由已有环境代理提供。"),
        tokenizer=dict(model="ViT-B-16", context_length=77, vocab_size=49408, transformers_needed=False,
            evidence="固定MobileCLIP配置选择base自有TextTransformer，get_tokenizer调用open_clip本地ViT-B-16分支；不是HFTokenizer。",
            references=["https://raw.githubusercontent.com/mlfoundations/open_clip/v2.20.0/src/open_clip/tokenizer.py", "https://raw.githubusercontent.com/mlfoundations/open_clip/v2.20.0/src/open_clip/factory.py", "https://pypi.org/pypi/open-clip-torch/2.20.0/json"]),
        bpe_resource=dict(archive_member=bpe_member, relative_destination="third_party/CLIP/clip/bpe_simple_vocab_16e6.txt.gz", gzip_bytes=len(compressed),
            gzip_sha256=hashlib.sha256(compressed).hexdigest(), expanded_text_bytes=len(text), expanded_text_sha256=hashlib.sha256(text).hexdigest(),
            extracted=False, note="纯文本源码解包跳过gz；运行副本需从同一固定zip按此成员/大小/SHA另提取，不必联网。"),
        private_scope=dict(
            env_before_import={"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": "task-private-config", "MPLCONFIGDIR": "task-private-mpl", "XDG_CACHE_HOME": "task-private-cache", "HF_HOME": "task-private-hf", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python"},
            settings="预置完整v0.0.6 settings.json且所有key/type合法；sync/hub/集成开关false，datasets/weights/runs均私有绝对目录。import会写settings/persistent_cache，必须限于该目录。",
            offline_boundary="两个YOLO环境开关只关闭ONLINE探测及auto-install，不拦所有URL下载。worker需实际无网络边界或受控拒绝网络访问；只允许本地图片与固定权重，缺文件fail。",
            lifetime="可信脚本从外部cwd以python-I启动，显式加入已核源码/私有target；不执行下载目录内未知模块；独立worker结束隔离进程内变更。",
            output="predict固定save/show/save_txt/save_crop/visualize=false，project/name私有，使用原渲染局部文件或内存数组，禁URL/camera/track/train/export。"),
        minimal_runtime_copy_patches=patches,
        other_observed_runtime_behavior=[
            "原utils import会全局替换torch.load/save，必须按既定新副本取消，不能声称原库无全局修改。",
            "get_text_pe构造完整MobileCLIP含图像分支，不只是tokenizer；timm仍实际依赖。",
            "MobileCLIP create_model_and_transforms默认重参数化；YOLO AutoBackend默认fuse、predictor可能warmup。这些必须记录，不把首次构造/融合当模型参数完全不变。",
            "标准返回是实例class/conf/bbox与二值mask，不是57通道稠密概率或校准像素分数。",
        ],
        limits="只覆盖冻结checkpoint静态opcodes、18类定义及最小入口依赖/副作用；未unpickle/torch.load/import外仓、未安装、未forward，不是完整仓库安全证明。")
    report["reviewer_script_sha256"] = digest(__file__)
    report["status"] = "static_review_completed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--finalize-review", action="store_true")
    args = parser.parse_args()
    root = args.asset_dir.resolve()
    if args.finalize_review:
        original = root / "asset_audit.json"
        final = root / "asset_review.json"
        require(not final.exists(), "Preserve existing final asset review")
        report = json.loads(original.read_text(encoding="utf-8"))
        require(report["status"] == "static_scan_completed" and report["files"] == {name: dict(bytes=size, sha256=value) for name, (size, value) in FIXED.items()}, "Fixed static scan identity")
        report["static_scan_receipt_sha256"] = digest(original)
        source_review(root, report)
        with final.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps(dict(status=report["status"], output=str(final), output_sha256=digest(final), inspector_sha256=digest(__file__),
                              custom_module_class_count=report["entry_review"]["custom_module_class_count"], source_safety_blockers_found=0), ensure_ascii=False))
        return
    result_path, source = root/"asset_audit.json", root/"source_40cd_v1"
    require(not result_path.exists() and not source.exists(), "Keep all old inspection attempts; output must be fresh")
    started = time.monotonic()
    report = dict(status="running", commit=COMMIT, hf_revision=REVISION, files={}, checkpoint_scans={},
                  inspector_sha256=digest(__file__), external_code_executed=False, pickle_loaded=False, installed=False, compiled=False)
    try:
        for name, (size, expected) in FIXED.items():
            path = root/name
            require(path.stat().st_size == size and digest(path) == expected, "Frozen asset size/SHA mismatch: " + name)
            report["files"][name] = dict(bytes=size, sha256=expected)
        receipt = json.loads((root/"receipt.json").read_text(encoding="utf-8"))
        require(receipt["status"] == "completed" and receipt["github_commit"] == COMMIT and receipt["hf_revision"] == REVISION, "Download receipt identity mismatch")
        meta = json.loads((root/"hf_metadata.json").read_text(encoding="utf-8"))
        require(meta["sha"] == REVISION, "HF revision mismatch")
        matches = [row for row in meta["siblings"] if row["rfilename"] == "yoloe-11s-seg.pt"]
        require(len(matches) == 1 and matches[0]["lfs"]["sha256"] == FIXED["yoloe-11s-seg.pt"][1], "HF LFS digest mismatch")
        report["provenance"] = dict(yoloe_hf_lfs_verified=True, mobileclip_publisher_sha_verified=False,
            mobileclip_first_official_https_download_frozen=True, download_receipt_sha256=digest(root/"receipt.json"))
        report["source"] = extract_text(root/"source.zip", source)
        for name in ("yoloe-11s-seg.pt", "mobileclip_blt.pt"):
            report["checkpoint_scans"][name] = scan_pickle(root/name)
        report["status"] = "static_scan_completed"
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic()-started
        with result_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps(dict(status=report["status"], output=str(result_path), output_sha256=digest(result_path),
            text_files=report.get("source", {}).get("text_files"), text_bytes=report.get("source", {}).get("text_bytes"),
            checkpoints={name: dict(unique_globals=value["unique_globals"], reduce_callable_counts=value["reduce_callable_counts"],
                static_metadata=value["static_metadata"], global_count=value["opcode_counts"].get("GLOBAL",0),
                stack_global_count=value["opcode_counts"].get("STACK_GLOBAL",0), data_pickle_bytes=value["data_pickle_bytes"])
                for name,value in report["checkpoint_scans"].items()}, error=report.get("error")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
