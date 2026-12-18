"""Rebuild from fixed prices and the original frozen v3 tree files."""
from pathlib import Path
import argparse,subprocess,sys,shutil
from core import HERE,V3,POOLS,verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    verify()
    archive=args.archive.resolve(strict=True)
    root=args.destination.resolve()
    root.mkdir(exist_ok=False,parents=True)
    work=root/'work'
    db=work/'data'
    out=root/'shock_recall_tests'
    results=out/'results'
    (out/'models').mkdir(parents=True)
    (results/'sensitivity').mkdir(parents=True)
    for f in [*HERE.glob('*.py'),*HERE.glob('*.json')]:
        shutil.copy2(f,out/f.name)
    # Copy only inputs required to repeat the diagnostic.
    import json
    for name in [*json.loads((HERE/'hashes.json').read_text()),'metrics.py','previous.py','pack.py','extract.py']:
        target=root/'shock_recall_v3'/name
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(V3/name,target)
    def run(script,*items):
        print(script,*items,flush=True)
        subprocess.run([sys.executable,'-Bu',str(script),*map(str,items)],check=True)
    run(V3/"extract.py",archive,db)
    for label,begin,end in [('learn','2016-01-01','2020-12-31'),('valid','2021-01-01','2022-12-31')]:
        run(out/'extract_panel.py',db,work/(label+'_parts'),'csi1000',begin,end)
        run(V3/'pack.py',db,work/(label+'_parts'),work/label,'new',begin,end)
    for m in POOLS:
        flags=['--extra'] if m.startswith('outside') else []
        if m=='outside0':
            flags.append('--bucket0')
        raw=work/(m+'_parts')
        run(out/'extract_panel.py',db,raw,'all' if flags else m,'2023-01-01','2026-12-16',*flags)
        run(out/'core.py',db,raw,work,m)
    run(out/'residual.py',work,work,out)
    run(out/'prediction.py',work,out)
    for folder in [results,results/'sensitivity']:
        run(out/'batch.py',db,work,folder,args.jobs)
        run(out/'returns.py',db,work,folder)
    run(out/"quality.py",work,results)
    run(out/'audit.py')

if __name__=='__main__':
    main()
