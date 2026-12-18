import sys,json
from pathlib import Path
from train import fit

if __name__=="__main__":
    work,pack=map(Path,sys.argv[1:3])
    choice=json.loads((pack/"results/choice.json").read_text())
    prefix="" if choice["choice"].startswith("split") else "add"
    fit(work,pack,[prefix+name+str(choice["horizon"]) for name in ["cue","history"]])
