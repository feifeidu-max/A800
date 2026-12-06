"""Return when the queued GPU input probes finish, or the queue stops."""

import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--completed", type=int, default=4)
    args = parser.parse_args()
    previous = None
    while True:
        if not args.state.is_file():
            time.sleep(10)
            continue
        data = json.loads(args.state.read_text(encoding="utf-8"))
        count = len(data.get("completed_stages", []))
        key = (data.get("status"), data.get("stage"), count)
        if key != previous:
            print(json.dumps({"status": key[0], "stage": key[1],
                              "completed_preparation_stages": count,
                              "training_started": data.get("training_started", False)}), flush=True)
            previous = key
        if count >= args.completed:
            return 0
        if data.get("status") in {"stage_failed", "interrupted", "lease_finished",
                                  "reservation_no_longer_usable", "preparation_completed", "completed"}:
            return 1
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
