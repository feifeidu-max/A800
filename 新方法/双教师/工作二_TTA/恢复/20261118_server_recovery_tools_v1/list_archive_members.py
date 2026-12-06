"""Read a short archive member listing; never extract or execute it."""
import sys
import tarfile
from itertools import islice
sys.stdout.reconfigure(encoding='utf-8')
for path in sys.argv[1:]:
    print(path)
    with tarfile.open(path, mode='r|gz') as archive:
        for member in islice(archive, 14):
            print(repr(member.name), member.size)
