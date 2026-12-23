"""Fit and seal CPU artifacts on full development complements. No holdout scorer."""
import argparse
import importlib.metadata
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

import run_rcaeval_phase_a_followup as a
from run_rcaeval_phase_b import shuffle

OUT=a.OUT/"frozen-pipeline"
MODELS=OUT/"models"
SEED=a.SEED
WIDTH=30
CONFIG=a.full.GRID[0]
CHANNELS=a.CHANNELS
GNN1_FIELDS=[*(f"{agg}_z_f{k}_{c}" for agg in ("max","mean") for k in (1,2) for c in CHANNELS),
             "coverage","degree_in_mean","degree_out_mean"]
CODE=("freeze_rcaeval_dev_pipeline.py","predict_frozen_rcaeval.py","reproduce_rcaeval_rf_errors.py",
      "run_rcaeval_phase_a_followup.py","run_rcaeval_phase_b.py",
      "audit_rcaeval_phase_a.py","audit_rcaeval_rf.py","audit_rcaeval_uncapped_rule.py","run_rcaeval_nested_dev.py",
      "train_rcaeval_full_dev.py","gnn0_rcaeval_dev.py","prepare_rcaeval_phase1.py","prepare_rcaeval_temporal.py",
      "register_rcaeval_gnn0_taxonomy.py","rcaeval_disk_guard.py")


def write(path,content):
    a.phasea.put(path,content)


def main_fit():
    a.pilot.check_resources(a.BASE)
    reproduced=a.pilot.common.read(a.OUT/"RF_REPRODUCTION.json")
    if abs(reproduced["hit_at_1"]-.8392)>.001:
        raise ValueError("The RF reproduction gate has not passed")
    assert str(a.full.DEVICE)=="cpu"
    torch.set_num_threads(1)
    splits,seal,key,meta,aliases=a.setup()
    timing={r["case"]:r for r in a.pilot.common.rows(a.pilot.common.verified(a.SRC,seal,"TIMING_METADATA.csv"))}
    clock=defaultdict(list)
    for r in a.pilot.common.rows(a.pilot.common.verified(a.SRC,seal,"CUTOFF_AUDIT.csv")):
        clock[r["case"]].append(r)
    OUT.mkdir()
    MODELS.mkdir()
    mlp=MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=SEED)
    settings={
        "seed":SEED,"device":"cpu","torch_threads":1,"width_s":WIDTH,
        "RF":a.model().get_params(),"MLP":mlp.get_params(),
        "GATv2":{"mode":"flat","depth":2,"hidden":CONFIG[1],"learning_rate":CONFIG[0],
                  "dropout":CONFIG[2],"fixed_epochs":CONFIG[3],"weight_decay":.001,"batch_size":a.full.BATCH_SIZE,
                  "objective":"per-case listwise negative log probability",
                  "shuffle":"directed degree-preserving destination swaps, rng seed = 1305 + first 8 hex digits of case token"},
        "GNN1":{"RF_features":GNN1_FIELDS,"threshold":.5,"anchor_s":[-180,-60],
                "normal_s":[-60,0],"injected_s":[0,60],"placebo_anchor_s":[-300,-180],
                "placebo_windows_s":[[-180,-120],[-120,-60]]},
        "GNN2":{"RF_full_features":a.DYNAMIC+a.STATIC,"MLP_edge_free_features":a.DYNAMIC,
                "GATv2_features":"anchor availability mask and two 30-second robust z frames and masks; topology is the tested condition",
                "anchor_s":[-180,-60],"window_s":[0,60],
                "nonfit_baselines":{"random_expected":"expected uniform rank over eligible candidate nodes",
                                    "max_robust_z_uncapped":"max over eligible frames and channels without clipping; all-missing score -1"}},
        "dev_rule":"per outer fold, union of earlier fit and validation; preserve outer exclusion. No early stopping or tuning on outer.",
        "package_versions":{k:importlib.metadata.version(k) for k in ["torch","torch-geometric","scikit-learn","numpy","polars","pyarrow","joblib"]},
    }
    write(OUT/"PIPELINE_CONFIG.json",settings)
    g1_cache,g2_cache={},{}
    index=[]
    for s in splits:
        a.pilot.check_resources(a.BASE)
        fit=sorted(a.scope(s))
        path=MODELS/f"{s['axis']}-{s['outer']}"
        path.mkdir()
        started=perf_counter()
        for case in fit:
            if case not in g1_cache:
                g1_cache[case]=a.phasea.features(a.SRC,seal,key,case,set(fit),timing,clock)
                g2_cache[case]=a.gnn2_case(case,set(fit),seal,key,meta,aliases,clock)
        g1=[r for case in fit for r in g1_cache[case]]
        cases=[g2_cache[case] for case in fit]
        assert len(g1)==2*len(fit) and set(x[1] for x in g1)=={0,1}
        classifier=a.model().fit([r[-1] for r in g1],[r[1] for r in g1])
        joblib.dump(classifier,path/"gnn1-rf.joblib",compress=3)
        dyn=np.concatenate([r["dynamic"] for r in cases])
        static=np.concatenate([r["static"] for r in cases])
        y=np.concatenate([np.arange(len(r["ids"]))==r["record"][1] for r in cases])
        rf=a.model().fit(np.column_stack((dyn,static)),y)
        joblib.dump(rf,path/"gnn2-rf-full.joblib",compress=3)
        mlp=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=SEED))
        mlp.fit(dyn,y)
        joblib.dump(mlp,path/"gnn2-mlp-edge-free.joblib",compress=3)
        for condition in ("real","shuffled"):
            records=[]
            for r in cases:
                item=r["record"]
                edges=shuffle(item[2],SEED+int(item[0][:8],16))[0] if condition=="shuffled" else item[2]
                records.append((*item[:2],edges,*item[3:]))
            tensors=a.full.assemble(records,"graph",SEED,"GNN2")
            torch.manual_seed(SEED)
            rng=np.random.default_rng(SEED)
            network=a.full.ResidualRanker("GNN2","flat",2,2,CONFIG[1],CONFIG[2])
            optim=torch.optim.AdamW(network.parameters(),lr=CONFIG[0],weight_decay=.001)
            network.train()
            for _ in range(CONFIG[3]):
                a.pilot.check_resources(a.BASE)
                for batch in a.full.minibatches(tensors,rng.permutation(len(tensors))):
                    optim.zero_grad(set_to_none=True)
                    a.full.loss_for(network,batch,"GNN2").backward()
                    optim.step()
            torch.save(network.state_dict(),path/f"gnn2-gatv2-{condition}.pt")
        assert all((path/n).is_file() for n in ("gnn1-rf.joblib","gnn2-rf-full.joblib","gnn2-mlp-edge-free.joblib",
                                               "gnn2-gatv2-real.pt","gnn2-gatv2-shuffled.pt"))
        item=dict(axis=s["axis"],outer=s["outer"],cases=len(fit),gnn1_windows=len(g1),
                  early_stopping=False,seconds=perf_counter()-started)
        print(item,flush=True)
        index.append(item)
    write(OUT/"DEV_FITS.json",index)


def freeze():
    config=OUT/"PIPELINE_CONFIG.json"
    fits=OUT/"DEV_FITS.json"
    assert len(a.pilot.common.read(fits))==14
    assert (a.OUT/"HOLDOUT_PROTOCOL.md").is_file()
    artifact_paths=sorted(p for p in MODELS.rglob("*") if p.is_file())
    assert len(artifact_paths)==70
    code_files=[Path("scripts")/f for f in CODE]
    spec_files=[config,fits,a.OUT/"HOLDOUT_PROTOCOL.md",a.OUT/"SPLITS.json",a.OUT/"SPLITS.sha256",a.OUT/"RF_REPRODUCTION.json"]
    provenance=[a.SRC/n for n in ("SEAL.json","SEAL.sha256","SPEC.json","SPEC.sha256","FOLDS.csv","TIMING_METADATA.csv",
                                  "CUTOFF_AUDIT.csv","ALIASES.csv","ROLES.csv")]
    provenance.extend(sorted(a.BASE.glob("parquet-*/validation.json")))
    provenance.append(a.BASE/"documented-edges.csv")
    paths=code_files+spec_files+artifact_paths+provenance
    manifest={"status":"frozen_before_holdout","holdout_scoring_performed":False,"artifact_count":len(artifact_paths),
              "seed":SEED,"files":{p.as_posix():a.pilot.common.digest(p) for p in paths}}
    target=a.OUT/"FROZEN_PIPELINE.json"
    write(target,manifest)
    (a.OUT/"FROZEN_PIPELINE.sha256").write_text(a.pilot.common.digest(target)+"  FROZEN_PIPELINE.json\n",encoding="ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","freeze"))
    args=p.parse_args()
    (main_fit if args.phase=="fit" else freeze)()
