"""Verify the public data release and extract only raw daily data as regular files."""
import argparse, hashlib, re, tarfile
from pathlib import Path

URL = "https://github.com/chenditc/investment_data/releases/download/2026-12-16/qlib_bin.tar.gz"
SHA = "bd9844a3a6b06a42d08fab42f610f1242e6e2be312e0506f6ddef903e6cb04ca"

def extract(archive, dest):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected data release. Check snapshot date and SHA-256.")
    dest.mkdir(parents=True,exist_ok=False)
    found=0
    with tarfile.open(archive,"r|gz") as z:
        for f in z:
            if not f.isfile() or not re.fullmatch(r"qlib_bin/(calendars/day(_future)?\.txt|instruments/[a-zA-Z0-9_]+\.txt|features/[a-zA-Z0-9]+/(close|open|high|low|factor|vwap|volume|change|adjclose)\.day\.bin)", f.name):
                continue
            target = dest / f.name.split("/",1)[1]
            if not 0 < f.size < 20_000_000:
                raise ValueError(f"Unexpected file size for {f.name}")
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as out:
                out.write(z.extractfile(f).read())
            found += 1
    print("Verified", SHA, found, "files")
    for f in sorted((dest/"instruments").glob("*.txt")):
        rows=f.read_text().splitlines()
        print(f.stem,len(rows),rows[:1],rows[-1:])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('dest', type=Path)
    a=p.parse_args()
    extract(a.archive,a.dest)
