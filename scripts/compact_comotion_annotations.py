#!/usr/bin/env python3
import argparse
from pathlib import Path
import time
import zipfile

import numpy as np


def compact(path):
    rows={}
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())==3:
            return
        for k in ('trajs_2d','valids','visibs'):
            with z.open(k+'.npy') as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0):
                    shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0):
                    shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
                else:
                    raise ValueError(f"Unknown NPY header: {version}")
                if dtype.hasobject:
                    raise ValueError("Expected numeric annotations")
                if fortran:
                    with z.open(k+'.npy') as whole:
                        rows[k]=np.lib.format.read_array(whole,allow_pickle=False)[:320].copy()
                    continue
                keep=(min(320,shape[0]),*shape[1:])
                v=f.read(int(np.prod(keep))*dtype.itemsize)
                rows[k]=np.frombuffer(v,dtype=dtype).reshape(keep)
    output=path.with_name('.anno-compact.npz')
    np.savez_compressed(output,**rows)
    output.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    end=time.monotonic()+45*60
    while True:
        pending=0
        for path in sorted(args.root.glob('*/anno.npz')):
            try:
                compact(path)
            except zipfile.BadZipFile:
                pending+=1  # Download is still writing this archive.
        if not args.watch or ((args.root/'manifest.json').exists() and not pending) or time.monotonic()>end:
            break
        time.sleep(12)


if __name__=='__main__':
    main()
