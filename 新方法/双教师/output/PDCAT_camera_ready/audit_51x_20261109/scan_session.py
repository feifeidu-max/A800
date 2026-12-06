import json, sys, re
p = sys.argv[1]
pat = re.compile(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 30
n = 0
for ln, line in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    if not pat.search(line):
        continue
    try:
        obj = json.loads(line)
    except Exception:
        continue
    payload = obj.get('payload', {})
    # collect text recursively
    texts = []
    def walk(x):
        if isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
        elif isinstance(x, str):
            if pat.search(x): texts.append(x)
    walk(payload)
    if texts:
        n += 1
        ts = obj.get('timestamp', '')
        typ = obj.get('type', '')
        print(f"\n===== line {ln} {ts} {typ} =====")
        for t in texts[:3]:
            print(t[:1500].replace('\n', '\n'))
        if n >= limit:
            break
print(f"\n[matched messages: {n}]")
