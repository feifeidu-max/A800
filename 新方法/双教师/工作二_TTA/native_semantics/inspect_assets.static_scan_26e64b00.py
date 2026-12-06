#!/usr/bin/env python3
"""Static RegionPLC asset inspection. No unpickling, torch import, or asset execution."""
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import pickletools
import re
import stat
import struct
import time
import zipfile

COMMIT = "648b7d78ad5c526a0b116969b449c13a1b3dfb03"
REVISION = "04e013690070d405baf132c25825640fecf7091b"
FIXED = {
    "source.zip": (18898921, "3666780227b4e77276ac7fc001b4143cd07495d406b5bd4cd827dfd09f3e9916"),
    "sparseunet16_569.pth": (30460004, "3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc"),
    "hf_metadata.json": (10171, "283fc9d1ab6f4b88cf5f71cf6c0c7569c80570a9cce30bc85ef62d3e147c9021"),
}
TEXT_SUFFIXES = {".py", ".pyi", ".yaml", ".yml", ".json", ".toml", ".txt", ".md", ".rst", ".ini", ".cfg", ".in", ".sh", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp", ".cmake"}
TEXT_NAMES = {"LICENSE", "NOTICE", "COPYING", "Makefile", "Dockerfile", ".gitignore", ".gitmodules", ".gitattributes"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_text(path, output):
    output.mkdir(parents=True, exist_ok=False)
    files, skipped, total, seen = {}, [], 0, set()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) <= 5000 and sum(x.file_size for x in entries) <= 128*1024*1024, "Source archive limit exceeded")
        for entry in entries:
            name = entry.filename
            member = PurePosixPath(name)
            require("\\" not in name and ":" not in name and "\x00" not in name, "Unsafe archive characters")
            require(member.parts and not member.is_absolute() and ".." not in member.parts and member.parts[0] == "PLA-"+COMMIT and name.rstrip("/") == str(member), "Unsafe archive path")
            require(all(part.rstrip(" .") == part and not re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", part) for part in member.parts), "Unsafe Windows path component")
            normalized = name.rstrip("/").casefold()
            require(normalized not in seen, "Duplicate archive path")
            seen.add(normalized)
            require(stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG, stat.S_IFDIR) and not entry.flag_bits & 1, "Symlink/special/encrypted archive entry")
            if entry.is_dir():
                continue
            relative = PurePosixPath(*member.parts[1:])
            if relative.suffix.lower() not in TEXT_SUFFIXES and relative.name not in TEXT_NAMES:
                skipped.append(dict(path=str(relative), bytes=entry.file_size))
                continue
            require(entry.file_size <= 8*1024*1024, "Source text member size exceeded")
            total += entry.file_size
            require(total <= 64*1024*1024, "Text total size exceeded")
            value = archive.read(entry)
            value.decode("utf-8")
            require(b"\x00" not in value, "NUL in claimed text")
            target = output.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(value)
            files[str(relative)] = dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest())
    return dict(directory=str(output), files=files, text_files=len(files), text_bytes=total, skipped_nontext=skipped)


class Token:
    """Inert symbolic global/storage/tensor; never imports, calls, or allocates tensors."""
    def __init__(self, kind, value=None):
        self.kind, self.value = kind, value


def summary(value):
    if isinstance(value, Token):
        return dict(kind=value.kind, value=value.value)
    if isinstance(value, dict):
        return dict(kind="mapping", size=len(value), keys=[str(k) for k in list(value)[:30]])
    if isinstance(value, (tuple, list, set)):
        return dict(kind=type(value).__name__, size=len(value))
    if isinstance(value, bytes):
        return dict(kind="bytes", size=len(value))
    return value


def parse_pickle(stream, reports):
    start = stream.tell()
    stack, memo, mark = [], {}, object()
    counts, globals_, reduces, builds = collections.Counter(), [], collections.Counter(), 0
    maximum = 0
    def pop_mark():
        index = len(stack)-1
        while index >= 0 and stack[index] is not mark:
            index -= 1
        require(index >= 0, "Unmatched pickle mark")
        values = stack[index+1:]
        del stack[index:]
        return values
    def store_pairs(mapping, values):
        require(type(mapping) is dict and len(values) % 2 == 0, "Static SETITEMS schema")
        for i in range(0, len(values), 2):
            key = values[i]
            require(type(key) in (str, int), "Nonliteral static mapping key")
            mapping[key] = values[i+1]
    for op, arg, position in pickletools.genops(stream):
        name = op.name
        counts[name] += 1
        require(sum(counts.values()) <= 500000 and stream.tell()-start <= 16*1024*1024, "Bounded pickle instruction scan exceeded")
        if name in ("PROTO", "FRAME"):
            pass
        elif name == "MARK":
            stack.append(mark)
        elif name in ("NONE", "NEWTRUE", "NEWFALSE"):
            stack.append(None if name == "NONE" else name == "NEWTRUE")
        elif name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8"):
            require(not isinstance(arg, (str, bytes)) or len(arg) <= 2*1024*1024, "Static scalar byte bound")
            stack.append(arg)
        elif name == "GLOBAL":
            module, cls = arg.split(" ", 1)
            qualified = module + "." + cls
            globals_.append(dict(qualified=qualified, position=position))
            stack.append(Token("global", qualified))
        elif name == "STACK_GLOBAL":
            cls, module = stack.pop(), stack.pop()
            require(type(cls) is type(module) is str, "Unresolved STACK_GLOBAL")
            qualified = module + "." + cls
            globals_.append(dict(qualified=qualified, position=position))
            stack.append(Token("global", qualified))
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            require(int(arg) in memo, "Unknown memo index")
            stack.append(memo[int(arg)])
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "EMPTY_SET":
            stack.append(set())
        elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
            items = pop_mark()
            if name == "DICT":
                value = {}; store_pairs(value, items)
            else:
                value = tuple(items) if name == "TUPLE" else list(items) if name == "LIST" else frozenset(items)
            stack.append(value)
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1]); items = tuple(stack[-n:]); del stack[-n:]; stack.append(items)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            store_pairs(stack[-1], [key, value])
        elif name == "SETITEMS":
            items = pop_mark(); store_pairs(stack[-1], items)
        elif name == "APPEND":
            value = stack.pop(); require(type(stack[-1]) is list, "APPEND nonlist"); stack[-1].append(value)
        elif name in ("APPENDS", "ADDITEMS"):
            items = pop_mark()
            if name == "APPENDS":
                require(type(stack[-1]) is list, "APPENDS nonlist"); stack[-1].extend(items)
            else:
                require(type(stack[-1]) is set, "ADDITEMS nonset"); stack[-1].update(items)
        elif name == "BINPERSID":
            value = stack.pop()
            require(isinstance(value, tuple) and value and value[0] == "storage", "Nonstorage persistent reference")
            storage_type = value[1]
            require(isinstance(storage_type, Token) and storage_type.kind == "global", "Unknown storage type token")
            stack.append(Token("storage", dict(storage_type=storage_type.value, key=str(value[2]), device=value[3], elements=value[4], view=value[5] if len(value)>5 else None)))
        elif name == "REDUCE":
            args, fn = stack.pop(), stack.pop()
            require(isinstance(fn, Token) and fn.kind == "global" and isinstance(args, tuple), "Unresolved REDUCE callable/args")
            reduces[fn.value] += 1
            if fn.value == "collections.OrderedDict":
                value = {}
                if args:
                    require(len(args) == 1, "OrderedDict argument count")
                    for key, item in args[0]:
                        store_pairs(value, [key, item])
            elif fn.value in ("torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor"):
                require(len(args) >= 4 and isinstance(args[0], Token) and args[0].kind == "storage", "Tensor rebuild metadata")
                require(isinstance(args[2], tuple) and isinstance(args[3], tuple) and len(args[2]) <= 16 and len(args[2]) == len(args[3]), "Tensor shape/stride metadata")
                require(all(type(x) is int and x >= 0 for x in args[2]), "Tensor dimensions")
                value = Token("tensor", dict(shape=list(args[2]), stride=list(args[3]), storage_offset=args[1], storage=args[0].value,
                                            requires_grad=args[4] if len(args)>4 else None))
            elif fn.value == "numpy.dtype":
                require(args == ("f4", False, True), "Only recorded float32 scalar dtype metadata supported")
                value = Token("numpy_dtype_metadata", dict(code="f4", state=None))
            elif fn.value == "_codecs.encode":
                require(len(args) == 2 and type(args[0]) is str and len(args[0]) == 4 and args[1] == "latin1", "Only bounded scalar latin1 payload supported")
                value = args[0].encode("latin1")
            elif fn.value == "numpy.core.multiarray.scalar":
                require(len(args) == 2 and isinstance(args[0], Token) and args[0].kind == "numpy_dtype_metadata" and type(args[1]) is bytes and len(args[1]) == 4, "Only recorded four-byte float32 scalar metadata supported")
                require(args[0].value["state"] == [3, "<", None, None, None, -1, -1, 0], "Scalar dtype state differs")
                value = struct.unpack("<f", args[1])[0]
            elif fn.value in ("builtins.set", "__builtin__.set"):
                value = set(args[0]) if args else set()
            else:
                raise ValueError("Unreviewed REDUCE in static metadata parser: " + fn.value)
            stack.append(value)
        elif name == "BUILD":
            state = stack.pop(); builds += 1
            if isinstance(stack[-1], Token) and stack[-1].kind == "numpy_dtype_metadata":
                require(state == (3, "<", None, None, None, -1, -1, 0), "Unexpected float32 dtype state")
                stack[-1].value["state"] = list(state)
            else:
                require(type(stack[-1]) is dict and isinstance(state, dict), "Only inert OrderedDict metadata BUILD supported")
        elif name == "POP":
            stack.pop()
        elif name == "DUP":
            stack.append(stack[-1])
        elif name == "STOP":
            require(len(stack) == 1, "Static final stack size")
        else:
            raise ValueError("Unsupported static opcode: " + name)
        require(len(stack) <= 50000 and len(memo) <= 100000, "Static stack/memo bound")
        maximum = max(maximum, len(stack))
    end = stream.tell()
    reports.append(dict(start=start, end=end, bytes=end-start, opcode_counts=dict(counts), globals=globals_, reduce_callable_counts=dict(reduces),
                        max_abstract_stack=maximum, build_metadata_operations=builds, result_summary=summary(stack[-1])))
    return stack[-1]


def scan_checkpoint(path):
    reports = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            items = [x for x in archive.infolist() if PurePosixPath(x.filename).name == "data.pkl"]
            require(len(items) == 1 and items[0].file_size <= 16*1024*1024, "Bounded unique data.pkl required")
            content = archive.read(items[0])
        payload = parse_pickle(io.BytesIO(content), reports)
        container, metadata = "torch_zip", {}
    else:
        with path.open("rb") as stream:
            magic = parse_pickle(stream, reports)
            protocol = parse_pickle(stream, reports)
            system = parse_pickle(stream, reports)
            require(magic == 0x1950a86a20f9469cfc6c and protocol == 1001 and type(system) is dict, "Unknown legacy Torch header")
            payload = parse_pickle(stream, reports)
            storage_keys = parse_pickle(stream, reports)
            require(isinstance(storage_keys, list) and all(type(k) is str for k in storage_keys), "Legacy storage key trailer")
            metadata = dict(magic=hex(magic), protocol=protocol, system=system, storage_key_count=len(storage_keys), raw_storage_offset=stream.tell(),
                            raw_storage_bytes_not_deserialized=path.stat().st_size-stream.tell())
        container = "torch_legacy_pickle_streams"
    require(type(payload) is dict, "Expected checkpoint metadata mapping")
    states = {}
    top = {}
    for key, value in payload.items():
        top[str(key)] = summary(value)
        if isinstance(value, dict):
            tensors = {str(name): item.value for name, item in value.items() if isinstance(item, Token) and item.kind == "tensor"}
            if tensors:
                states[str(key)] = dict(tensor_count=len(tensors), tensor_metadata=tensors, non_tensor_keys=[str(name) for name,item in value.items() if not isinstance(item,Token) or item.kind != "tensor"])
    all_globals = sorted({x["qualified"] for section in reports for x in section["globals"]})
    reduce_counts = collections.Counter()
    for section in reports:
        reduce_counts.update(section["reduce_callable_counts"])
    return dict(container=container, legacy_metadata=metadata, pickle_streams=reports, top_level_metadata=top, state_mappings=states,
                unique_globals=all_globals, reduce_callable_counts=dict(reduce_counts), torch_loaded=False, unpickled=False,
                note="仅pickletools符号解释：所有global/callable/storage/tensor均为惰性元数据，不导入/调用任何序列化符号。未读取张量数值，未证明运行兼容。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--scan-existing-text", action="store_true")
    args = parser.parse_args()
    root = args.asset_dir.resolve()
    source, output = root/"source_648b_v1", root/"asset_audit.json"
    require(not output.exists(), "Preserve prior audit output")
    previous = None
    if args.scan_existing_text:
        previous = json.loads((root/"asset_audit_attempt1_failed.json").read_text(encoding="utf-8"))
        require(previous["status"] == "failed" and previous["error"] == "ValueError: Unreviewed REDUCE in static metadata parser: numpy.dtype", "Only known bounded-metadata parser failure may reuse text")
        expected = previous["source"]["files"]
        actual = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file()}
        require(set(actual) == set(expected), "Existing extracted text set changed")
        for name, path in actual.items():
            require(digest(path) == expected[name]["sha256"], "Existing extracted text identity changed")
    else:
        require(not source.exists(), "Preserve prior text output")
    start = time.monotonic()
    report = dict(status="running", commit=COMMIT, hf_revision=REVISION, inspector_sha256=digest(__file__), files={},
                  external_code_executed=False, torch_loaded=False, unpickled=False, installed=False)
    try:
        for name, (size, expected) in FIXED.items():
            require((root/name).stat().st_size == size and digest(root/name) == expected, "Fixed asset size/SHA mismatch: " + name)
            report["files"][name] = dict(bytes=size, sha256=expected)
        receipt = json.loads((root/"receipt.json").read_text(encoding="utf-8"))
        meta = json.loads((root/"hf_metadata.json").read_text(encoding="utf-8"))
        require(receipt["status"] == "completed" and receipt["github_commit"] == COMMIT and receipt["hf_revision"] == meta["sha"] == REVISION, "Receipt/revision identity")
        rows = [row for row in meta["siblings"] if row["rfilename"] == "pretrained_models/sem_seg/scannet_annotation_free/sparseunet16_569.pth"]
        require(len(rows) == 1 and rows[0]["size"] == FIXED["sparseunet16_569.pth"][0] and rows[0]["lfs"]["sha256"] == FIXED["sparseunet16_569.pth"][1], "HF LFS identity")
        report["hf_lfs_verified"] = True
        report["source"] = previous["source"] if previous is not None else extract_text(root/"source.zip", source)
        report["checkpoint"] = scan_checkpoint(root/"sparseunet16_569.pth")
        report["status"] = "static_scan_completed"
    except Exception as error:
        report.update(status="failed", error=type(error).__name__+": "+str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic()-start
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        cp = report.get("checkpoint", {})
        print(json.dumps(dict(status=report["status"], output=str(output), output_sha256=digest(output), inspector_sha256=report["inspector_sha256"],
            source_text_files=report.get("source", {}).get("text_files"), source_text_bytes=report.get("source", {}).get("text_bytes"),
            checkpoint_container=cp.get("container"), checkpoint_globals=cp.get("unique_globals"), top_level_metadata=cp.get("top_level_metadata"),
            state_counts={k:v["tensor_count"] for k,v in cp.get("state_mappings",{}).items()}, error=report.get("error")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
