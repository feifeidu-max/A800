#!/usr/bin/env python3
"""Receive stdout of verified orphaned HCIS controllers without signaling them."""
import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time


STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
TARGETS = {
    2826911: ['run_query_batch_pool.py', '--stage', str(STAGE), '--reservation-id', '35'],
    3001503: ['drive_sc200_e6_phase1.py', '--core-sha256',
              '2df9d101357588b2367b5be860b4ea4cffb0cc5975da703232e8908fb3f8b7bd'],
    3027892: ['run_blueprint_supplement.py', '--reservation-id', '35'],
}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(pid, extra):
    base = Path('/proc') / str(pid)
    need(base.stat().st_uid == os.getuid(), 'target is not owned by this user')
    raw = (base / 'stat').read_text(encoding='ascii')
    fields = raw[raw.rindex(')') + 2:].split()
    need(int(fields[1]) == 1 and fields[0] != 'Z', 'target is not an orphaned live controller')
    first, *args = extra
    expected = ['/usr/bin/python3', '-I', '-B', str(STAGE / first), *args]
    exact = (base / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    need(exact == [os.fsencode(x) for x in expected], 'unrecognized process signature')
    pipe = base / 'fd/1'
    name = os.readlink(pipe)
    need(name.startswith('pipe:['), 'stdout is not an orphaned pipe')
    return pipe, name, int(fields[19])


def relay(out):
    records = []
    selected = selectors.DefaultSelector()
    logs = {}
    for pid, extra in TARGETS.items():
        row = dict(pid=pid, controller=extra[0], attached=False)
        fd = None
        try:
            pipe, name, started = identity(pid, extra)
            fd = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            need(identity(pid, extra) == (pipe, name, started) and
                 os.readlink(f'/proc/self/fd/{fd}') == name, 'stdout identity changed during attach')
            log = (out / f'controller_{pid}.log').open('xb', buffering=0)
            logs[fd] = log
            selected.register(fd, selectors.EVENT_READ)
            row.update(attached=True, start_ticks=started)
            fd = None
        except (OSError, RuntimeError) as exc:
            row['reason'] = str(exc)
        finally:
            if fd is not None:
                os.close(fd)
        records.append(row)
    with (out / 'relay_identity.json').open('x', encoding='utf-8') as f:
        json.dump({'controllers': records, 'commands_sent_to_controllers': False}, f, indent=2)
    deadline = time.monotonic() + 75000
    try:
        while logs and time.monotonic() < deadline:
            for ready, _ in selected.select(timeout=30):
                fd = ready.fd
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if data:
                    logs[fd].write(data)
                else:
                    selected.unregister(fd)
                    logs.pop(fd).close()
                    os.close(fd)
    finally:
        selected.close()
        for fd, log in logs.items():
            log.close()
            os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--child', action='store_true')
    a = p.parse_args()
    need(sys.flags.isolated and sys.dont_write_bytecode and a.out.parent == STAGE, 'unexpected relay context')
    if a.child:
        return relay(a.out)
    a.out.mkdir(mode=0o700)
    with (a.out / 'driver.log').open('xb') as log:
        child = subprocess.Popen(['/usr/bin/python3', '-I', '-B', str(Path(__file__).resolve()), '--out', str(a.out),
                                  '--child'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    print(json.dumps({'read_only_relay_pid': child.pid, 'private_log_dir': str(a.out)}))


if __name__ == '__main__':
    main()
