import subprocess
import shutil
for argv in ([shutil.which('ssh'), 'a800', 'true'], [shutil.which('bash'), '-lc', 'ssh a800 true']):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=45)
    print({'executable': argv[0], 'rc': result.returncode, 'stdout': result.stdout[-500:], 'stderr': result.stderr[-1000:]})
