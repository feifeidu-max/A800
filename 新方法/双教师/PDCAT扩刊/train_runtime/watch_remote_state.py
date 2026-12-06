"""Watch a persisted remote experiment state using reconnectable short queries."""

import argparse
import json
from pathlib import PurePosixPath
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--success", action="append", required=True)
    args = parser.parse_args()
    path = PurePosixPath(args.state)
    root = PurePosixPath("/chencen005/users/duqifei/pdcat_ext_train_v1")
    if not path.is_absolute() or ".." in path.parts or root not in path.parents:
        raise ValueError("state must belong to the isolated PDCAT experiment")
    source = ("from pathlib import Path; import json; p=Path(" + repr(str(path)) + "); "
              "print(p.read_text() if p.is_file() else json.dumps({'status':'state_not_created'}))")
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "a800",
               "python3 -I -c " + shlex.quote(source)]
    previous = None
    failures = 0
    terminal = {"preparation_failed", "stage_failed", "interrupted", "lease_finished",
                "reservation_no_longer_usable"}
    while True:
        try:
            result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=20)
            if result.returncode:
                raise RuntimeError(result.stderr.strip()[:300])
            state = json.loads(result.stdout)
            failures = 0
        except (subprocess.SubprocessError, RuntimeError, ValueError, OSError) as exc:
            failures += 1
            if failures in {1, 5, 20, 60}:
                print(json.dumps({"status": "monitor_reconnecting", "consecutive_failures": failures,
                                  "detail": str(exc)[:300]}), flush=True)
            if failures >= 120:
                return 2
            time.sleep(15)
            continue
        key = (state.get("status"), state.get("stage"), tuple(state.get("ready_cases", [])),
               len(state.get("completed_cpu_stages", state.get("completed_stages", []))))
        if key != previous:
            print(json.dumps(state), flush=True)
            previous = key
        if state.get("status") in args.success:
            return 0
        if state.get("status") in terminal:
            return 1
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
