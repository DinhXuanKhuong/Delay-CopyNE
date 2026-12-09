"""Print oracle-pruned NE examples without loading all events into memory."""
import argparse
import csv
import gzip
import json
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--run',required=True);parser.add_argument('--condition')
parser.add_argument('--limit',type=int,default=10);parser.add_argument('--onset-only',action='store_true')
args=parser.parse_args();root=Path(args.run)
dictionary={int(v):k for k,v in json.loads((root/'dictionary.json').read_text()).items()}
shown=0
with (root/'pruning_event_index.csv').open(encoding='utf-8-sig') as f:
    for item in csv.DictReader(f):
        if args.condition and item['condition']!=args.condition:continue
        with gzip.open(root/item['path'],'rt',encoding='utf-8') as events:
            for line in events:
                ev=json.loads(line)
                rejected=ev['onset_gt_pruned'] if args.onset_only else ev['gt_pruned_count']
                if not rejected:continue
                output={**ev,'condition':item['condition'],'key':item['key'],
                    'gt_pruned_entities':[dictionary[i] for i in ev['gt_pruned_ids']]}
                print(json.dumps(output,ensure_ascii=False));shown+=1
                if shown>=args.limit:raise SystemExit(0)
