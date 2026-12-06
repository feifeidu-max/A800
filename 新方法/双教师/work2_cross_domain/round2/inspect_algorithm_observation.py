from pathlib import Path
from collections import Counter
import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument('directory')
args = parser.parse_args()
root = Path(args.directory)
record = json.loads((root/'observed_prefix.json').read_text(encoding='utf-8'))
prefix = json.loads((root/'prefix_probe.json').read_text(encoding='utf-8'))
observer = record['observer_report']
statuses = Counter(row.get('tuner',{}).get('status',row.get('post_error','missing')) for row in observer['records'])
summary = dict(historical_match=prefix['historical_feature_exact'],first_feature=prefix['first']['first4096_sha256'],
               registered=observer['modules_registered'],calls=observer['observed_calls'],
               completed=observer['completed_calls'],statuses=dict(statuses))
print(json.dumps(summary,ensure_ascii=False,indent=2))
for row in observer['records'][:2]:
    print(json.dumps({key:row.get(key) for key in ('module','module_call','configuration','tuner','pre_error','post_error')},
                     ensure_ascii=False,indent=2))
