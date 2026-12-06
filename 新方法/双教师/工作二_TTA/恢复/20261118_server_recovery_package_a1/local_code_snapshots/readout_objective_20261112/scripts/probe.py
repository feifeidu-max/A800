"""Read-only JSON probe; target liveness comes only from its launch receipt PID."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    receipt = Path(sys.argv[1])
    job = json.loads(receipt.read_text(encoding='utf-8'))
    now = time.time()
    out = Path(job['out'])
    try:
        os.kill(job['pid'], 0)
        stat = Path('/proc/%d/stat' % job['pid']).read_text().split(') ', 1)[1].split()[0]
        alive = stat != 'Z'
    except (ProcessLookupError, FileNotFoundError):
        alive = False
    except PermissionError:
        alive = True
    done, total, message = 0, None, '初始化/检查中'
    progress = out / 'progress.json'
    if progress.exists():
        data = json.loads(progress.read_text())
        done = int(data.get('done', 0))
        total = data.get('total')
        message = data.get('message', '运行中')
    elif job['stage'] == 'preflight':
        total = 8
        try:
            done = sum('all lambdas done' in line for line in Path(job['log']).read_text().splitlines())
        except FileNotFoundError:
            pass
    success = Path(job['success_file']).is_file()
    failed = (out / 'terminal.json').is_file()
    if success:
        done = total if total is not None else 1
        total = total if total is not None else 1
    gpu = None
    try:
        row = subprocess.check_output(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                        '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
        gpu = [float(v.strip()) for v in row.split(',')]
    except Exception:
        pass
    print(json.dumps({'alive': alive, 'success': success, 'failed': failed,
                      'done': done, 'total': total, 'message': message,
                      'elapsed': now - job['started'], 'gpu': gpu,
                      'stage': job['stage'], 'key': job['key']}))


if __name__ == '__main__':
    main()
