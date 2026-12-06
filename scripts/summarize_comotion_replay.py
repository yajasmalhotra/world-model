import argparse
import json
from pathlib import Path
import statistics


def read(p):
    return json.loads(p.read_text())


def verify_and_summarize(primary, replay):
    for key in ('metric_order','counts','by_source','macro_mean_pixels','paired_source_bootstrap_relative_gain_ci95'):
        if primary[key]!=replay[key]:
            raise ValueError(f"Replay changed primary {key}")
    raw={}
    fixed=('cases','error_sum','support_used','shuffled_used','tracker_lost','coverage_ever','moving',
           'moving_error_sum','stationary_error_sum','age_bins')
    if len(primary['rows'])!=len(replay['rows']):
        raise ValueError("Window count mismatch")
    for a,b in zip(primary['rows'],replay['rows']):
        if any(a.get(k)!=b.get(k) for k in (*fixed,'source','scene','start')):
            raise ValueError("Window outputs differ")
        if not b['cases']: continue
        z=raw.setdefault(b['source'],dict(cases=0,emitted_changed=0,emitted_oracle_error=0.,
                                            emitted_actual_error_saved=0.,camera_error=0.))
        for k in ('cases','emitted_changed','emitted_oracle_error','emitted_actual_error_saved'):
            z[k]+=b[k]
        z['camera_error']+=b['error_sum'][1]
    cam=primary['macro_mean_pixels'][1]
    avg=lambda k:statistics.mean(v[k]/v['cases'] for v in raw.values())
    screen,_,support,shuffled=primary['macro_mean_pixels']
    b,t=primary['tracking_seconds']
    oracle_px=cam-avg('emitted_oracle_error')
    return dict(by_source=raw,oracle_error_pixels=oracle_px,
                oracle_relative_gain_vs_screen=(screen-oracle_px)/screen,
                h8_events=primary['counts']['cases'],source_groups=len(raw),
                support_changed=sum(x['emitted_changed'] for x in raw.values()),
                oracle_relative_gain_vs_camera=avg('emitted_oracle_error')/cam,
                observed_relative_gain_vs_camera=avg('emitted_actual_error_saved')/cam,
                relative_gain_vs_screen=(screen-support)/screen,
                relative_gain_vs_shuffled=(shuffled-support)/shuffled,
                all_controls_runtime_ratio=t/b)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('primary',type=Path)
    p.add_argument('replay',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    d=verify_and_summarize(read(a.primary),read(a.replay))
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in d.items() if k!='by_source'},indent=2))


if __name__=='__main__':
    main()
