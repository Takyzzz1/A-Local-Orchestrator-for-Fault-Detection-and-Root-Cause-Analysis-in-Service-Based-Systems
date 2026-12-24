"""Schedule GNN0 blocks with a small CPU budget and write completion records."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
from run_gnn0_26_improvement import ROOT, SEQUENCE, guard, save_json

def main():
    logdir=ROOT/"logs"
    logdir.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(("src","scripts")),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    def act(block,mode):
        if block=="B1" and mode in {"base","B1","B1_shuffle"}:
            # Existing slots complete independently; only resume after their expected files appear.
            expected=22
            folder=ROOT/block/mode
            seconds=0
            while len(list(folder.glob("*.npz")))<expected and seconds<900:
                guard()
                time.sleep(15)
                seconds+=15
            if len(list(folder.glob("*.npz")))==expected:
                return mode,0
        with (logdir/f"{block}-{mode}.log").open("ab") as f:
            result=subprocess.run([sys.executable,"scripts/run_gnn0_26_improvement.py",block,"--modes",mode],env=env,stdout=f,stderr=f)
        return mode,result.returncode
    for block,modes in SEQUENCE.items():
        guard()
        if block=="B1":
            # Execute classical comparators concurrently with the already running neural slots.
            modes=tuple(m for m in modes if m not in {"base","B1","B1_shuffle"})+("base","B1","B1_shuffle")
        with ThreadPoolExecutor(max_workers=2) as pool:
            res=dict(pool.map(lambda mode:act(block,mode),modes))
        save_json(ROOT/block/"completion.json",res)
        with (ROOT/"STATUS.md").open("a",encoding="utf-8") as f:
            f.write(f"\n- {block} processes finished. Return codes: {res}.\n")
        print(block,res,flush=True)
        subprocess.run([sys.executable,"scripts/report_gnn0_26_improvement.py",block],env=env,check=False)
    subprocess.run([sys.executable,"scripts/report_gnn0_26_improvement.py","B7"],env=env,check=False)
if __name__=="__main__":
    main()
