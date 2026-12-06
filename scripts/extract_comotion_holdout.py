import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

root=Path('.')
exclude={'r4_new_f','scene_d78_0318_3rd'}
class Digest:
    def __init__(self):
        self.sha=hashlib.sha256()
        self.size=0
    def read(self,n):
        v=sys.stdin.buffer.read(n)
        self.sha.update(v)
        self.size+=len(v)
        return v
stream=Digest()
counts={}
with tarfile.open(fileobj=stream,mode='r|gz',bufsize=1024*1024) as archive:
    for m in archive:
        p=Path(m.name)
        if not m.isfile() or len(p.parts)<3 or p.parts[0]!='test':
            continue
        scene=p.parts[1]
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+',scene) or scene in exclude or scene in ('.','..'):
            continue
        if scene not in counts:
            counts[scene]=0
            print('scene',scene,'compressed_bytes',stream.size,flush=True)
        frame=re.fullmatch(r'rgb_(\d+)\.jpg',p.name)
        if not (p.name=='anno.npz' or (p.parent.name=='rgbs' and frame and int(frame[1])<320)):
            continue
        dest=root/scene/p.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(archive.extractfile(m).read())
        counts[scene]+=1
while stream.read(1024*1024):
    pass
expected='14b457a456035c11d0e8b5d5f96d658be1b97cbfbe0f266f6358f16eb4cffdea'
actual=stream.sha.hexdigest()
if actual != expected or stream.size!=26521309703 or len(counts)<8:
    raise ValueError((actual,stream.size,counts))
(root/'manifest.json').write_text(json.dumps({'sha256':actual,'bytes':stream.size,'scenes':counts},indent=2)+'\n')
print('verified',actual,counts,flush=True)
