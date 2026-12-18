from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
from core import MAIN,POOLS,SEEDS,MODELS

def run(db,work,res,jobs):
    tasks=[(m,str(s)) for s in SEEDS for m in MAIN]+[(m,'avg') for m in POOLS if m not in MAIN]
    def one(pair):
        m,s=pair
        with (work/f"{res.name}_trade_{m}_{s}.log").open('w') as log:
            subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('portfolio.py')),
                            str(db),str(work),str(res),m,*[g+s for g in MODELS]],stdout=log,stderr=log,check=True)
        print('Done',m,s,flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as threads:
        list(threads.map(one,tasks))
if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
