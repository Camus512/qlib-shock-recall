from pathlib import Path
import sys,json
from pack import pack
def build(db,root,source):
    design=json.loads(Path(__file__).with_name('design.json').read_text())
    kind="new" if (source/"csi1000/manifest.json").exists() else "prior"
    pack(db,root/"train",root/"learn","new",*design["train"])
    pack(db,source/"csi1000",root/"valid",kind,*design["validation"])
    for m in ["csi1000","csi300","csi500","nonmember"]:
        pack(db,root/"extra" if m=="nonmember" else source/m,root/m,
             "new" if m=="nonmember" else kind,*design["evaluation"])
if __name__=="__main__":
    build(*map(Path,sys.argv[1:4]))
