"""Run one read-only remote audit with bounded connection retries and fresh evidence."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    script, out = Path(args.script).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    code = script.read_text(encoding="utf-8")
    (out / "script_identity.json").write_text(json.dumps({"path": str(script),
        "sha256": hashlib.sha256(script.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    final = None
    for attempt in range(1, 5):
        raw_path, err_path = out / ("attempt%d.jsonl" % attempt), out / ("attempt%d.stderr" % attempt)
        print("只读预测核查连接，第 %d 次尝试" % attempt, flush=True)
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                   "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "a800",
                   "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= /usr/bin/python3.10 -I -B -"]
        with raw_path.open("x", encoding="utf-8", newline="\n") as raw, err_path.open("x", encoding="utf-8", newline="\n") as err:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                       text=True, encoding="utf-8", errors="strict")
            process.stdin.write(code)
            process.stdin.close()
            for line in process.stdout:
                raw.write(line)
                raw.flush()
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    print("远端非结构化输出已保留", flush=True)
                    continue
                if value.get("kind") == "progress":
                    if value.get("stage") == "predictions":
                        print("预测复算 %d/%d | 已用 %.0f秒 | 余约 %.0f秒 | %s | CPU4，GPU未使用" % (
                            value["done"], value["total"], value["elapsed_seconds"], value["eta_seconds"], value["key"]), flush=True)
                    elif value.get("stage") == "registration_complete":
                        print("%s 完成 | ΔHM %+.6fpp | 混淆矩阵逐元素一致" % (value["key"], value["delta_hm"]), flush=True)
                    else:
                        print("查询几何与标签身份核对完成：%d场景" % value["scenes"], flush=True)
                elif value.get("kind") == "result":
                    final = value["value"]
            rc = process.wait()
        if rc == 255:
            print("SSH 瞬断，保留本次记录并重试", flush=True)
            continue
        if rc != 0:
            print(err_path.read_text(encoding="utf-8")[-6000:], flush=True)
            raise SystemExit(rc)
        if final is None:
            raise ValueError("Remote result missing")
        artifacts = out / "artifacts"
        artifacts.mkdir(exist_ok=False)
        count = 0
        with raw_path.open(encoding="utf-8") as stream:
            for line in stream:
                value = json.loads(line)
                if value.get("kind") != "artifact":
                    continue
                relative = Path(value["path"])
                assert not relative.is_absolute() and ".." not in relative.parts
                raw = base64.b64decode(value["data"], validate=True)
                assert hashlib.sha256(raw).hexdigest() == value["sha256"]
                path = artifacts / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as target:
                    target.write(raw)
                count += 1
        with (out / "result.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(final, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("全部核查完成：%d份完整场景预测，%d件原始封存文件归档。" % (
            final["query_predictions_checked"], count), flush=True)
        return
    raise SystemExit("SSH 连续失败，证据保留；未生成通过结论")


if __name__ == "__main__":
    main()
