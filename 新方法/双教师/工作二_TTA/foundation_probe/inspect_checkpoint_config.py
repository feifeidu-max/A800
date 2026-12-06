#!/usr/bin/env python3
"""Read only approved numeric checkpoint config; no model or official imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
WEIGHT_SHA = "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
CONFIG_SHA = "666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923"
WEIGHT_BYTES = 434008287


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def type_name(value):
    return type(value).__module__+"."+type(value).__qualname__


def typed(value):
    result = {"type": type_name(value)}
    if isinstance(value, dict):
        require(all(isinstance(k, str) for k in value), "non-string config key")
        result["items"] = {k: typed(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        result["items"] = [typed(v) for v in value]
    elif value is None or type(value) in (str, bool, int, float):
        result["value"] = value
    else:
        raise ValueError("unexpected config object: "+type_name(value))
    return result


def diff(left, right, path="$", include_types=True):
    out = []
    if include_types and type(left) is not type(right):
        out.append(dict(path=path, kind="type", checkpoint_type=type_name(left), json_type=type_name(right)))
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            at = path+"."+key
            if key not in left:
                out.append(dict(path=at, kind="json_only", json_value=typed(right[key])))
            elif key not in right:
                out.append(dict(path=at, kind="checkpoint_only", checkpoint_value=typed(left[key])))
            else:
                out.extend(diff(left[key], right[key], at, include_types))
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            out.append(dict(path=path, kind="length", checkpoint_length=len(left), json_length=len(right)))
        for i in range(min(len(left), len(right))):
            out.extend(diff(left[i], right[i], path+"["+str(i)+"]", include_types))
        for i in range(min(len(left), len(right)), len(left)):
            out.append(dict(path=path+"["+str(i)+"]", kind="checkpoint_only", checkpoint_value=typed(left[i])))
        for i in range(min(len(left), len(right)), len(right)):
            out.append(dict(path=path+"["+str(i)+"]", kind="json_only", json_value=typed(right[i])))
    elif left != right:
        out.append(dict(path=path, kind="value", checkpoint_value=typed(left), json_value=typed(right)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    weight, config, output = (Path(v).resolve() for v in (args.weight, args.config, args.output))
    require(output not in (weight, config) and not output.exists(), "refuse input/output overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    started, lock = time.monotonic(), threading.RLock()
    report = dict(status="running", mode="CPU_weights_only_config_inspection", model_constructed=False, forward_count=0,
                  official_code_imported=False, query_GT_read=False, cpu_threads=4, wall_seconds=30,
                  weight_path=str(weight), config_path=str(config), runner_sha256=sha(__file__))
    def save():
        with output.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    def expire():
        with lock:
            if report["status"] == "running":
                report.update(status="budget_exhausted", elapsed_seconds=time.monotonic()-started)
                save()
                os._exit(2)
    timer = threading.Timer(28, expire); timer.daemon=True; timer.start()
    try:
        require(weight.stat().st_size == WEIGHT_BYTES, "weight byte count differs")
        report["weight_sha256"] = sha(weight); report["config_sha256"] = sha(config)
        require(report["weight_sha256"] == WEIGHT_SHA and report["config_sha256"] == CONFIG_SHA, "unapproved asset SHA")
        expected = json.loads(config.read_text(encoding="utf-8"))
        import torch
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        report["runtime"] = dict(python=sys.version, torch=torch.__version__, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])
        checkpoint = torch.load(str(weight), map_location="cpu", weights_only=True)
        require(type(checkpoint) is dict and "config" in checkpoint, "checkpoint config missing")
        actual = checkpoint["config"]
        require(type(actual) is dict and type(expected) is dict, "config must be dictionaries")
        report.update(checkpoint_top_keys=list(checkpoint), checkpoint_config_keys=sorted(actual), json_config_keys=sorted(expected),
                      checkpoint_config_typed=typed(actual), json_config_typed=typed(expected), raw_structural_diff=diff(actual, expected))
        normalized = json.loads(json.dumps(actual, allow_nan=False))
        report["checkpoint_config_json_normalized"] = normalized
        report["json_config"] = expected
        report["normalized_structural_diff"] = diff(normalized, expected)
        report["equal_after_json_roundtrip"] = normalized == expected
        report["type_only_difference"] = bool(report["raw_structural_diff"]) and normalized == expected
        report["state_dict_summary"] = dict(entries=len(checkpoint.get("state_dict", {})),
            all_values_CPU_tensors=all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in checkpoint.get("state_dict", {}).values()))
        require(sha(weight) == WEIGHT_SHA and sha(config) == CONFIG_SHA, "assets changed during diagnostic")
        with lock:
            report.update(status="completed", elapsed_seconds=time.monotonic()-started)
            save()
    except Exception as error:
        with lock:
            report.update(status="failed", error=type(error).__name__+": "+str(error), elapsed_seconds=time.monotonic()-started)
            if not output.exists():
                save()
    finally:
        timer.cancel()
    print(json.dumps({k:report[k] for k in ("status", "equal_after_json_roundtrip", "type_only_difference", "raw_structural_diff", "normalized_structural_diff", "elapsed_seconds") if k in report}, indent=2), flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
