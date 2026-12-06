from pathlib import Path
from time import perf_counter
import json,sys,platform
import argparse
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument("cache",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_rgb_hidden_forecast import batch_priors,prior_at
scenes=[]
for f in sorted(args.cache.glob('*.npz')):
 with np.load(f,allow_pickle=False) as a:
  xy=a['xy']; visibility=~a['occ']; tq=a['tq']
  for i,q in enumerate(tq): visibility[i,:q]=False
  p,t=np.indices((xy.shape[0],xy.shape[1]-1))
  scenes.append((xy,visibility,p.ravel(),t.ravel()+1))
report={"clip_windows":len(scenes),"queries_per_run":sum(len(s[2]) for s in scenes),"platform":platform.machine(),"runs":[]}
for ii in range(3):
 t0=perf_counter()
 checks=[]
 for xy,vis,p,t in scenes:
  sample=[(k,z) for k,(np_,nt) in enumerate(zip(p,t)) if (z:=prior_at(xy,vis,np_,nt)) is not None]
  checks.append(sample)
 scalar=perf_counter()-t0
 t0=perf_counter()
 batch=[batch_priors(*s) for s in scenes]
 vector=perf_counter()-t0
 for a,(ix,b) in zip(checks,batch):
  assert [k for k,_ in a]==ix.tolist()
  if len(ix): np.testing.assert_allclose(np.stack([z for _,z in a]),b[:,:3],rtol=1e-11,atol=1e-11)
 report['runs'].append({'scalar_three_priors_s':scalar,'batched_four_priors_s':vector,
                        'predictions':sum(len(x[0]) for x in batch)})
print(report)
args.output.write_text(json.dumps(report,indent=2)+'\n')
