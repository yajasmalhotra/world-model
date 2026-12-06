import json
import argparse
from pathlib import Path
import sys
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("cache",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_rgb_hidden_forecast import score_window,summarize,BOUNDS
rows=[]
for f in sorted(args.cache.glob('*/*.npz')):
    with np.load(f,allow_pickle=False) as a:
        gt=a["gt"]
        valid=np.isfinite(gt).all(2)&((gt>=1)&(gt<255)).all(2)
        r=score_window((a["xy"],a["baseline_occ"],gt,np.ones_like(valid),(~a["gt_occ"])&valid,a["query"][:,0].astype(int),0.,0.))
        rows.append((json.loads(str(a["row"]))["name"],r))
events=[e for _,r in rows for e in r["events"]]
result={"scope":"Convenience subset of retained frozen RoboTAP predictions, not the full benchmark; gaps may include out-of-frame intervals",
        "clips":len(rows),"annotated_returns":sum(r["annotated_returns"] for _,r in rows),
        "all":summarize(events),"by_gap":{str(lo):summarize([e for e in events if lo<=e[0]<=hi]) for lo,hi in BOUNDS},
        "clip_names":[n for n,_ in rows]}
args.output.write_text(json.dumps(result,indent=2)+"\n")
print(len(rows),result['annotated_returns'],result['all'])
