"""Rebuild in an empty directory. Compressed snapshots and cache files stay outside the package."""
import argparse
from pathlib import Path
import subprocess,sys,shutil,json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    src=Path(__file__).resolve().parent
    archive=a.archive.resolve(strict=True)
    root=a.destination.resolve()
    root.mkdir(exist_ok=False,parents=True)
    work=root/"work"
    out=root/"shock_recall_v3"
    out.mkdir()
    for f in [*src.glob("*.py"),src/"design.json"]:
        shutil.copy2(f,out/f.name)
    def run(name,*args):
        print(name,*args,flush=True)
        subprocess.run([sys.executable,'-Bu',str(out/(name+".py")),*map(str,args)],check=True)
    design=json.loads((src/"design.json").read_text())
    res=out/"results"
    db=work/"data"
    run("test_operator")
    run("extract",archive,db)
    run("prepare",db,work/"train","csi1000",*design["train"])
    run("prepare",db,work/"extra","all",*design["evaluation"],"--extra")
    for market in ["csi300","csi500","csi1000"]:
        run("prepare",db,work/"source"/market,market,design["validation"][0],design["evaluation"][1])
    run("build",db,work,work/"source")
    run("train",work,out,"base","v2","sum5","split5","sum20","split20")
    run("choose",work,res)
    run("ablate",work,out)
    run("verify_real",db,work,res)
    run("evaluate",work,out)
    run("permutation",work,out)
    run("placebo",work,out)
    run("audit")
if __name__=="__main__":
    main()
