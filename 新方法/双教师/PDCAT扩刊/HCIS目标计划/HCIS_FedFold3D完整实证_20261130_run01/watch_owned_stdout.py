#!/usr/bin/env python3
"""Collect logs only if another known HCIS controller loses its SSH parent."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time


STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
WATCH = {
    2818663: ('drive_dual_scpp_support.py', '--stage', str(STAGE)),
    2845425: ('run_query_batch_pool.py', '--stage', str(STAGE), '--reservation-id', '57'),
    2866128: ('drive_active_pair_phase1.py', '--stage', str(STAGE)),
    2927897: ('drive_scpp_stream_gpu5.py',),
    2937068: ('run_scpp_aligned_gpu6.py', '--stage', str(STAGE), '--evaluator-sha256',
              'a4f9d13ae976951887303e49d7ed947606e6c44e2a0054eb373238e881582023'),
    2987877: ('drive_phase1_scpp_query_gpu5.py',),
    3030793: ('run_blueprint_supplement.py', '--reservation-id', '57'),
}


def signature(pid, expected):
    p = Path('/proc') / str(pid)
    if p.stat().st_uid != os.getuid():
        raise RuntimeError('wrong owner')
    stat = (p / 'stat').read_text(encoding='ascii')
    tail = stat[stat.rindex(')') + 2:].split()
    if tail[0] == 'Z':
        raise RuntimeError('controller exited')
    arguments = (p / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    if arguments != [os.fsencode(x) for x in ('/usr/bin/python3', '-I', '-B', str(STAGE / expected[0]), *expected[1:])]:
        raise RuntimeError('unexpected controller identity')
    return int(tail[1]), int(tail[19]), p / 'fd/1'


def relay(out):
    attached = {}
    pending = {}
    with (out / 'events.jsonl').open('x', encoding='utf-8', buffering=1) as events:
        def report(**row):
            events.write(json.dumps(row, ensure_ascii=True) + '\n')

        for pid, expected in WATCH.items():
            try:
                _, stamp, _ = signature(pid, expected)
            except (OSError, RuntimeError) as exc:
                report(pid=pid, action='not_watched', reason=str(exc))
            else:
                pending[pid] = stamp
                report(pid=pid, action='watch_verified_controller', start_ticks=stamp)
        deadline = time.monotonic() + 99000
        with selectors.DefaultSelector() as reads:
            while (pending or attached) and time.monotonic() < deadline:
                for pid, known in list(pending.items()):
                    fd = None
                    try:
                        parent, stamp, stdout = signature(pid, WATCH[pid])
                        if stamp != known:
                            raise RuntimeError('not the original process')
                        if parent != 1:
                            continue
                        if not os.readlink(stdout).startswith('pipe:['):
                            raise RuntimeError('controller has no stdout pipe')
                        fd = os.open(stdout, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
                        if signature(pid, WATCH[pid])[:2] != (1, known):
                            raise RuntimeError('identity changed during attachment')
                        handle = (out / f'controller_{pid}.log').open('xb', buffering=0)
                        reads.register(fd, selectors.EVENT_READ)
                        attached[fd] = handle
                        fd = None
                        report(pid=pid, action='read_own_orphan_stdout')
                    except (OSError, RuntimeError) as exc:
                        report(pid=pid, action='leave_unchanged', reason=str(exc))
                    finally:
                        if fd is not None:
                            os.close(fd)
                    pending.pop(pid)
                for key, _ in reads.select(timeout=30):
                    try:
                        incoming = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if incoming:
                        attached[key.fd].write(incoming)
                    else:
                        reads.unregister(key.fd)
                        attached.pop(key.fd).close()
                        os.close(key.fd)
        for fd, log in attached.items():
            log.close()
            os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--child', action='store_true')
    a = p.parse_args()
    if a.out.parent != STAGE or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('unexpected observer context')
    if a.child:
        return relay(a.out)
    a.out.mkdir(mode=0o700)
    with (a.out / 'driver.log').open('xb') as log:
        child = subprocess.Popen(['/usr/bin/python3', '-I', '-B', str(Path(__file__).resolve()), '--out', str(a.out),
                                  '--child'], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, close_fds=True)
    print(json.dumps({'observer_pid': child.pid, 'scope': 'own logs only', 'logs': str(a.out)}))


if __name__ == '__main__':
    main()
