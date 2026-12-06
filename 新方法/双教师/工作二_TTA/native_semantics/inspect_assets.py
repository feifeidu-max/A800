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


def finish_review(root, report):
    source = root / "source_648b_v1"
    checkpoint = report["checkpoint"]
    metadata = checkpoint["state_mappings"]["model_state"]["tensor_metadata"]
    counts = dict(collections.Counter(name.split(".")[0] for name in metadata))
    require(counts == {"global_step": 1, "backbone_3d": 396, "adapter": 14, "task_head": 1, "caption_head": 1}, "Fixed state key groups changed")
    essential = [
        "tools/cfgs/scannet_models/zs/spconv_clip_caption_sparseunet16.yaml",
        "tools/cfgs/dataset_configs/scannet_dataset.yaml", "docs/DATASET.md",
        "pcseg/models/vision_backbones_3d/spconv_unet_indoor.py",
        "pcseg/models/model_utils/unet_blocks.py", "pcseg/utils/spconv_utils.py",
        "pcseg/models/adapter/vl_adapter.py", "pcseg/models/model_utils/basic_block_1d.py",
        "pcseg/models/vision_backbones_3d/vfe/indoor_vfe.py",
        "pcseg/models/vision_backbones_3d/vfe/vfe_template.py",
        "pcseg/models/head/text_seg_head.py", "pcseg/models/head/caption_head.py",
        "pcseg/models/vision_networks/network_template.py", "pcseg/models/vision_networks/sparseunet_textseg.py",
        "pcseg/datasets/scannet/scannet_dataset.py", "pcseg/datasets/dataset.py",
        "pcseg/models/__init__.py", "pcseg/models/text_networks/__init__.py",
        "pcseg/models/text_networks/text_models.py", "pcseg/models/text_networks/prompt_template.py",
        "pcseg/external_libs/softgroup_ops/ops/functions.py",
        "pcseg/external_libs/softgroup_ops/ops/src/softgroup_api.cpp",
        "pcseg/external_libs/softgroup_ops/ops/src/softgroup_ops.cpp",
        "pcseg/external_libs/softgroup_ops/ops/src/voxelize/voxelize.cpp",
        "pcseg/external_libs/softgroup_ops/ops/src/voxelize/voxelize.cu",
    ]
    entry_files = {}
    for name in essential:
        actual = digest(source/name)
        require(actual == report["source"]["files"][name]["sha256"], "Reviewed entry identity changed")
        entry_files[name] = actual
    report["entry_review"] = dict(
        status="固定checkpoint与原生16通道密集路径静态核查完成；可继续专用无GT工程实现，实际加载/GPU算子需后续验收",
        reviewed_entry_files_sha256=entry_files,
        model=dict(name="SparseUNetTextSeg", native_not_previous_joint_32=True,
            backbone=dict(name="SparseUNetIndoor", in_channels=6, mid_channels=16, block_residual=True, block_reps=2, num_blocks=7,
                          block_channels=[16,32,48,64,80,96,112], custom_1x1=True, norm=dict(type="BatchNorm1d", eps=.0001, momentum=.1)),
            adapter=dict(name="VLAdapter", channels=[16,80,512], exact_layers=["Linear(16,80,bias=True)", "BatchNorm1d80 eps1e-4 momentum0.1", "ReLU", "Linear(80,512,bias=True)", "BatchNorm1d512 eps1e-4 momentum0.1", "ReLU"],
                         output_feature_normalization=False),
            text=dict(model="OpenAI CLIP ViT-B/16", template="{}", embedding_dim=512, normalize_text=True, inference_logit_scale=1.0,
                      reuse_fixed_CLIP_source_only=True, MobileCLIP_forbidden=True, text_embedding_file_from_old20_not_reused=True)),
        checkpoint=dict(total_tensor_keys=413, groups=counts, epoch=checkpoint["top_level_metadata"]["epoch"], iteration=checkpoint["top_level_metadata"]["it"],
            best_epoch=checkpoint["top_level_metadata"]["best_epoch"], best_metric=checkpoint["top_level_metadata"]["best_metric"],
            version=checkpoint["top_level_metadata"]["version"], filename_not_used_to_infer_metric=True,
            tensor_values_read=False, module_pickle=False,
            special_scalar="仅best_metric使用numpy dtype f4/小端4字节scalar；静态工具用固定dtype状态+struct.unpack('<f')解释，不调用numpy重建。",
            loading="后续专用CPU loader先试weights_only=True；若Torch2.1不支持所需有限numpy标量白名单，停止并另审受限方案，禁止weights_only=False回退。"),
        strict_loading=dict(backbone_required_keys=396, adapter_required_keys=14,
            all_retained_keys_exact=True, sole_shape_replacement="task_head.cls_head.weight [20,512] -> [57,512] from fixed full57 CLIP B/16 identity embeddings",
            retained_nonprediction_keys={"global_step":[1], "caption_head.caption_logit_scale":[]},
            nonprediction_key_policy="不能作为unexpected或missing静默丢弃；保留对应存储并严格核载入，可不调用caption训练前向。",
            checkpoint_conv_layout="示例input_conv[16,3,3,3,6]，当前checkpoint为spconv KRSC布局；不能预设旧RSCK或全局transpose。每个原生spconv层先核确切shape/布局，不匹配先停止。",
            forbidden="原network_template.load_params_from_file调用strict=False并只填匹配shape，不能直接复用；也不能使用remap_from旧联合配置。"),
        input_contract=dict(
            source_xyz_units="原ScanNet PLY米制坐标，逐行保留原point_id，无axisAlignment/旋转/尺度归一半径",
            center="xyz_centered = xyz - xyz.mean(axis=0)，一次全场景均值；不按chunk/crop重新居中",
            rgb="color_float / 127.5 - 1，合法原RGB[0,255]对应[-1,1]，不重复缩放",
            features="按RGB三维在前、centeredXYZ三维在后拼接，最终连续float32[N,6]",
            grid="scaled=xyz_centered*50; scaled-=scaled.min(0); grid=scaled.astype(int64); prepend batch zero =>[N,4]，坐标顺序batch,x,y,z",
            spatial_shape="max(grid_xyz)+1，逐轴下限128；eval不crop到512，不丢>250000点",
            dtype="官方PointGroup准备公式未强制float64。保持实际PLY堆叠/固定coord输入dtype进行mean/grid；标准f4 xyz/u1 RGB合成堆叠为float32，当前固定coord.npy应以float32契约核实，不强制float64。进入voxel特征统一float32。",
            dtype_correction="已撤回早先仅凭经验称通常float64的建议；最终实现以原字段/输入dtype为证据，不以该推测改变格点。",
            author_document="docs/DATASET.md第4行指向PointGroup原准备脚本，固定仓库自身不含该脚本",
            upstream_reference=dict(url="https://raw.githubusercontent.com/dvlab-research/PointGroup/master/dataset/scannetv2/prepare_data_inst.py",
                bytes=3683, sha256="1e7fca1164234cf262bc7321a231fca1cad7b6f4b82409d313b4e69e55cf1be2", formula_lines=[34,35,49,50],
                scope="本次只读到的作者文档链接快照；master可变，不能充当训练时预处理版本的不可变证明。"),
            data_boundary="只原coord/color，无label/instance/caption/region/p0读取。原ScanNetDataset会读GT与caption，禁止直接实例化原数据集。"),
        voxel_mapping=dict(
            functions="voxelization_idx(CPU contiguous int64[N,4], batchsize=1, mode=4) -> output_coords[M,4], input_map[N], output_map[M,maxActive+1]",
            native_exports=["voxelize_idx", "voxelize_fp", "voxelize_bp"],
            feature_pool="voxelization(CUDA contiguous float32[N,6], CUDA int32 output_map, mode4 mean)",
            inverse="input_map就是原点到voxel索引，代码命名v2p_map；voxel_scores[input_map.long()]恢复全部原点原顺序，不做nearest-neighbor近似映射",
            required_checks=["output_coords[input_map]逐行等于原grid，包括batch列", "output_map计数及点索引覆盖每个原点恰一次", "mode4输出等于合成分组均值", "backbone输出voxel顺序与输入规则核验后才能套input_map"],
            native_usage="只复用已核native softgroup_ops.so导出、固定新wrapper；不复用旧editable pcseg的模型/配置/加载器。GPU7默认stream和GPU合成小例仍须实测。"),
        no_GT_dense_forward=dict(
            route="IndoorVFE/native mean -> SparseUNetIndoor -> VLAdapter -> adapter_feats @ normalized_text57.T * 1 -> input_map gather",
            labels="TextSegHead.forward第134行无条件读取batch['labels']仅存输出元数据；不用原head forward，不伪造GT作为推理输入。数学分类式不依赖label。",
            disable=["原ignore_class_idx[0,1,19]的旧20类屏蔽", "base/novel gate与binary_head", "class mapping", "adapter_feats_mask/pred_mask/caption过滤", "pseudo_label_generation", "test_x4_split及merge_4_parts", "训练augment/crop/shuffle/elastic", "caption/kd/instance分支前向"],
            scores="保存完整N×57，argmax沿固定57词表；不得把旧20类valid_class_idx复制到新词表。"),
        minimal_dependencies=dict(compute=["Torch", "NumPy", "spconv.pytorch2.3.6及其现有cumm", "固定softgroup_ops native与wrapper", "固定OpenAI CLIP/BPE+文本编码依赖"],
            config=["PyYAML", "EasyDict（如沿配置构造）"],
            import_hazards="pcseg.models顶层连带导入全部head；caption_head在import时拉pool_by_idx自定义扩展，common_utils无条件SharedArray。最小专用副本须明确import路径/仅推理叶模块，不能借旧editable包填缺项或伪造sys.modules。",
            training_only_not_needed_for_direct_dense_route=["pool_by_idx caption聚合", "instance clustering/NMS", "SharedArray数据缓存", "caption JSON/pickle/GT dataset", "BERT/transformers", "MobileCLIP"],
            original_text_loader="text_models.get_clip_model先_download且JIT失败后torch.load；不要调用该在线入口，用已冻结CLIP B/16本地资产的受控专用路径。"),
        native_reuse_evidence_from_coordinator=dict(
            independently_rechecked_on_server_by_this_agent=False,
            path="/duqifei/duqifei/fewshot/gfs-vl-official/pointcept/models/PLA/pcseg/external_libs/softgroup_ops/softgroup_ops.cpython-38-x86_64-linux-gnu.so",
            bytes=13436472, sha256="65f4acefacb7db22e215bf75a3e242a9da891fb5a64139e82baf6b69ca581e89",
            CPU_import_reported_success=True,
            five_installed_source_files_reported_equal_to_fixed_source={name:entry_files[name] for name in essential if name.startswith("pcseg/external_libs/softgroup_ops/")},
            limitation="已装源码与固定源一致且CPU import成功不证明so由该源码构建，也不证明GPU算子正确；GPU小例是后续门。"),
        blockers_for_unmodified_official_entry=["原load_params_from_file允许partial strictFalse", "原TextSegHead需要labels并按旧20类ignore屏蔽", "原dataset会读GT/caption", "原text loader可能自动下载", "直接导入旧editable pcseg可能混用旧实现"],
        decision="可继续专用N7-A工程构造与合成测试；未授权/执行任何模型，不批准原test.py端到端直接运行",
        limits="168文本安全提取与必需入口静态检查，不整仓证明；legacy5段仅元数据符号解释，没有torch.load/unpickle/外仓import/模型/安装/server探测。")
    report["reviewer_script_sha256"] = digest(__file__)
    report["status"] = "static_review_completed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--scan-existing-text", action="store_true")
    parser.add_argument("--finalize-review", action="store_true")
    args = parser.parse_args()
    root = args.asset_dir.resolve()
    if args.finalize_review:
        report = json.loads((root/"asset_audit.json").read_text(encoding="utf-8"))
        require(report["status"] == "static_scan_completed" and report["commit"] == COMMIT, "Fixed static scan status")
        output = root/"asset_review.json"
        require(not output.exists(), "Preserve prior final review")
        report["static_scan_sha256"] = digest(root/"asset_audit.json")
        finish_review(root, report)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps(dict(status=report["status"], output=str(output), output_sha256=digest(output), inspector_sha256=digest(__file__),
                              checkpoint_tensor_keys=413, backbone_keys=396, adapter_keys=14), ensure_ascii=False))
        return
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
