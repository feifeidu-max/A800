"""Relay a trusted local recovery script through ssh a800 and record output."""
import argparse
import base64
import datetime
import json
import subprocess
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--script', required=True)
    p.add_argument('--input-json')
    p.add_argument('--out', required=True)
    p.add_argument('--timeout', type=int, default=180)
    a = p.parse_args()
    folder = Path(a.out)
    if folder.exists():
        raise RuntimeError('refuse existing output directory')
    folder.mkdir(parents=True)
    code = Path(a.script).read_bytes()
    raw = json.loads(Path(a.input_json).read_text(encoding='utf-8')) if a.input_json else {}
    encoded = base64.b64encode(code).decode('ascii')
    launcher = ('import base64,io,sys\n'
                'sys.stdin=io.StringIO(' + repr(json.dumps(raw, ensure_ascii=True)) + ')\n'
                'exec(compile(base64.b64decode(' + repr(encoded) + '),' + repr(Path(a.script).name) + ',"exec"),'
                '{"__name__":"__main__"})\n')
    started = datetime.datetime.now().astimezone().isoformat()
    try:
        result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','a800',
                                '/usr/bin/python3 -I -B -'], input=launcher.encode('utf-8'),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=a.timeout)
        (folder / 'stdout.txt').write_bytes(result.stdout)
        (folder / 'stderr.txt').write_bytes(result.stderr)
        status = {'started': started, 'finished': datetime.datetime.now().astimezone().isoformat(),
                  'returncode': result.returncode, 'script': str(Path(a.script).resolve())}
        (folder / 'status.json').write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
        print(result.stdout.decode('utf-8', errors='replace'))
        if result.stderr:
            print(result.stderr.decode('utf-8', errors='replace'), file=sys.stderr)
        return result.returncode
    except subprocess.TimeoutExpired as error:
        (folder / 'stdout.txt').write_bytes(error.stdout or b'')
        (folder / 'stderr.txt').write_bytes(error.stderr or b'')
        status = {'started': started, 'finished': datetime.datetime.now().astimezone().isoformat(),
                  'returncode': None, 'status': 'local_wait_timeout_remote_state_requires_check'}
        (folder / 'status.json').write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(status))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
