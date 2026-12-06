"""Run the remote inventory through ssh a800 without writing remote files."""
import argparse
import base64
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--hash', choices=('none', 'core', 'all-geometry'), default='none')
    parser.add_argument('--timeout', type=int, default=180)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if out.exists():
        raise RuntimeError('refuse existing inventory evidence output')
    out.mkdir(parents=True)
    root = Path(args.package) / 'payload' / 'raw_four_settings'
    ledger_bytes = (root / 'plans_v1' / 'source_ledger.json').read_bytes()
    manifest_bytes = (root / 'plans_v1' / 'manifest.json').read_bytes()
    payload = {'ledger': json.loads(ledger_bytes), 'manifest': json.loads(manifest_bytes),
               'ledger_sha256': hashlib.sha256(ledger_bytes).hexdigest(),
               'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest()}
    code = Path(__file__).with_name('inventory_remote.py').read_text(encoding='utf-8')
    encoded = base64.b64encode(code.encode('utf-8')).decode('ascii')
    serialized = json.dumps(payload, ensure_ascii=True)
    launcher = ('import base64,io,sys\n'
                'sys.argv=["inventory_remote.py","--hash",' + repr(args.hash) + ']\n'
                'sys.stdin=io.StringIO(' + repr(serialized) + ')\n'
                'exec(compile(base64.b64decode(' + repr(encoded) + '),"inventory_remote.py","exec"),'
                '{"__name__":"__main__"})\n')
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
               'a800', '/usr/bin/python3 -I -B -']
    record = {'started_local': datetime.datetime.now().astimezone().isoformat(),
              'action': 'read_only_remote_inventory_via_ssh_a800',
              'remote_write_performed': False, 'hash_mode': args.hash}
    try:
        result = subprocess.run(command, input=launcher.encode('utf-8'),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=args.timeout, check=False)
        stdout = result.stdout.decode('utf-8', errors='replace')
        stderr = result.stderr.decode('utf-8', errors='replace')
        (out / 'stdout.txt').write_text(stdout, encoding='utf-8')
        (out / 'stderr.txt').write_text(stderr, encoding='utf-8')
        record['returncode'] = result.returncode
        if result.returncode == 0:
            report = json.loads(stdout)
            with (out / 'inventory.json').open('x', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
            record['status'] = 'remote_inventory_complete'
        else:
            record['status'] = 'blocked_ssh_authentication' if 'Permission denied' in stderr else 'remote_inventory_failed'
            record['error'] = stderr[-3000:]
    except subprocess.TimeoutExpired:
        record.update(status='timed_out', returncode=None)
    except (OSError, ValueError) as error:
        record.update(status='failed', error=str(error), returncode=None)
    record['finished_local'] = datetime.datetime.now().astimezone().isoformat()
    with (out / 'connection_status.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if record['status'] == 'remote_inventory_complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
