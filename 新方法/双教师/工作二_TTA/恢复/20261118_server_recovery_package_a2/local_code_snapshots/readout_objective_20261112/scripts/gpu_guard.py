"""Hold a nonblocking per-GPU lock for one child process."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent.parent
    path = root.parent / '.duqifei_work2_gpu7_20261112.lock'
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('GPU7 experiment lock already held')
        return subprocess.call(sys.argv[1:], stdin=subprocess.DEVNULL)


if __name__ == '__main__':
    raise SystemExit(main())
