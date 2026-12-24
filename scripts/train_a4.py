"""Locked pooled v4/v5 evaluation, with an exclusive gate for sealed data."""

import argparse
from collections import Counter
from datetime import time as at
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

import train_v4_a3 as prior
from collect_phase4x_v5 import DATA as V5
from collect_t2_v2 import OUT, now, sha, write_json
from logrca.training.cohort_gatv2 import GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame
from train_t2_v2 import reachable

RUN = OUT / "A4"
AMENDMENT = OUT.parent / "preregistered_amendment_A4.json"
TASKS, MODES, SEEDS = prior.TASKS, prior.MODES, prior.SEEDS
METHODS = ("P0", "P2", "P3", "cascade")
METRICS = {"root": ("Hit@1", "MRR"), "impact": ("AP", "AP_lift"), "fault": ("ROC_AUC",)}
CASCADE_AP = .50


def policy():
    digest = prior.digest(AMENDMENT)
    expected = (AMENDMENT.parent/"PREREGISTERED_AMENDMENT_A4_SHA256.txt").read_text().split()[0]
    if digest != expected:
        raise ValueError("A4 policy hash mismatch")
    p = json.loads(AMENDMENT.read_bytes())
    for name, value in p["inputs_sha256"].items():
        if prior.digest(AMENDMENT.parent/name) != value:
            raise ValueError(f"A4 locked input differs: {name}")
    fix = AMENDMENT.with_name("preregistered_A4_p3_correction.json")
    correction = json.loads(fix.read_bytes())
    if correction["a4_sha256"]!=digest or correction["evaluator_sha256"]!=prior.digest(Path(__file__)) or (
        prior.digest(fix)!=fix.with_suffix(".sha256").read_text().split()[0]
    ):
        raise ValueError("A4 P3 correction provenance mismatch")
    return p, digest


def v5_records(split):
    manifest = prior.digest(OUT/"v5/cluster_manifest.json")
    protocol = prior.digest(OUT.parent/"preregistered-v5.json")
    rows = []
    for line in (OUT/"v5/ledger.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["split"] != split:
            continue
        blob = (V5/split/(entry["id"]+".json")).read_bytes()
        row = json.loads(blob)
        if sha(blob) != entry["sha256"] or (row["split"], row["incident_id"], row["family"]) != (
            split, entry["id"], entry["family"]
        ) or (row["manifest_sha256"], row["policy_sha256"]) != (manifest, protocol):
            raise ValueError("V5 bundle provenance mismatch")
        rows.append(row)
    return rows


def records(cohort, split):
    rows = prior.records(split) if cohort == "v4" else v5_records(split)
    for row in rows:
        row["cohort"] = cohort
    return rows


def development(p):
    rows = []
    for cohort in ("v4", "v5"):
        subset = records(cohort, "dev")
        if len(subset) != p["development"]["rows"][cohort] or (
            sorted({r["family"] for r in subset}) != sorted(p["development"][cohort])
        ):
            raise ValueError("Development count or family membership differs")
        rows.extend(subset)
    if len({r["incident_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate incident key")
    return rows


def phases(row):
    if row["cohort"] == "v5":
        return row["observed_baseline"], row["observed_symptoms"]
    return tuple({n: obs["degraded"] for n, obs in w["nodes"].items()}
                 for w in (row["baseline"][-1], row["symptoms"][0]))


def frame(rows, mode, roots=None):
    features, edges, slots = [], [], []
    for i, row in enumerate(rows):
        cand, down = row["candidates"], row["downstream"]
        source = [(e["source"], e["target"]) for e in row["dependency_edges"]]
        if row["edges_available_at"] > row["prediction_cutoff"]:
            raise ValueError("Post-cutoff graph")
        relays = sorted({n for e in source for n in e} - set(cand) - set(down))
        nodes = cand + down + relays
        lookup = {n:j for j,n in enumerate(nodes)}
        lookup_edges = [(lookup[a],lookup[b]) for a,b in source]
        if mode == "shuffled":
            rng = np.random.default_rng(int(sha(row["incident_id"].encode())[:8],16))
            perm = np.r_[rng.permutation(3), 3+rng.permutation(4), 7+rng.permutation(len(relays))]
            lookup_edges = [(int(perm[a]),int(perm[b])) for a,b in lookup_edges]
        phase_slots = []
        for phase, sample in enumerate(phases(row)):
            offset = len(features)
            phase_slots.append(list(range(offset, offset+7)))
            for j,node in enumerate(nodes):
                values = [float(j<3),float(3<=j<7),float(j>=7),float(sample.get(node,0)),float(node in sample)]
                if roots is not None:
                    values.append(float(phase == 1 and roots[i] == j))
                features.append(values)
            if mode != "edge_free":
                edges.extend((offset+a,offset+b) for s,t in lookup_edges for a,b in ((s,t),(t,s)))
        slots.append(phase_slots)
    x = torch.tensor(features)
    e = torch.tensor(edges,dtype=torch.long).reshape(-1,2).T.contiguous()
    y = {"fault":torch.tensor([[0.,1.]]*len(rows)),
         "root":torch.tensor([r["candidates"].index(r["root_uid"]) for r in rows]),
         "impact":torch.tensor([[r["impact_by_uid"][n] for n in r["downstream"]] for r in rows],dtype=torch.float32)}
    return ((EntityFrame(x,e,torch.arange(len(x))),), torch.tensor(slots), mode=="edge_free"), y


def make(tasks, cascade=False):
    return GATv2SnapshotHead(5+int(cascade),len(tasks),prior.CONFIG)


def output(model, packed, tasks):
    frames, slots, removed = packed
    gathered = model(frames,allow_isolated_batch=removed)[slots]
    return {task:prior.unpack(gathered[:,:,:,i],task) for i,task in enumerate(tasks)}


def fit(packed, y, tasks, seed, cascade=False):
    prior.check_resources()
    torch.manual_seed(seed)
    model = make(tasks,cascade)
    opt = torch.optim.AdamW(model.parameters(),lr=.012)
    for _ in range(55):
        opt.zero_grad()
        prior.losses(output(model,packed,tasks),y,tasks).backward()
        opt.step()
    return model.eval()


def top(scores):
    return np.where((scores == scores.max(1,keepdims=True)).sum(1) == 1,scores.argmax(1),-1)


def independent(models, packed):
    return {t:output(model,packed,(t,))[t] for t,model in models.items()}


def fusion_net():
    return nn.Sequential(nn.Linear(8,16),nn.ELU(),nn.Linear(16,8))


def fusion_features(models,packed):
    frames, slots, removed = packed
    predictions = {task:model(frames,allow_isolated_batch=removed)[slots][...,0] for task,model in models.items()}
    return torch.cat((predictions["fault"].mean(2,keepdim=True),predictions["root"][:,:,:3],
                      predictions["impact"][:,:,3:]),dim=2)


def fusion_scores(model, features):
    z = model(features)
    return {"fault":z[:,:,0],"root":z[:,1,1:4],"impact":z[:,1,4:]}


def fit_meta(meta,y,seed):
    torch.manual_seed(seed)
    model = fusion_net()
    opt = torch.optim.AdamW(model.parameters(),lr=.012)
    for _ in range(55):
        opt.zero_grad()
        prior.losses(fusion_scores(model,meta),y,TASKS).backward()
        opt.step()
    return model.eval()


def fit_bundle(rows, mode, cache):
    group = np.asarray([r["family"] for r in rows])
    ids = tuple(sorted(set(group)))
    packed, y = frame(rows,mode)
    inner = {seed:torch.empty((len(rows),2,8)) for seed in SEEDS}
    with torch.set_grad_enabled(True):
        for g in ids:
            subset = [r for r in rows if r["family"]!=g]
            test = np.flatnonzero(group==g)
            valid,_ = frame([rows[i] for i in test],mode)
            train,yt = frame(subset,mode)
            for seed in SEEDS:
                key = (mode,tuple(sorted(set(group)-{g})),seed)
                if key not in cache:
                    cache[key] = {t:fit(train,yt,(t,),seed) for t in TASKS}
                with torch.no_grad():
                    inner[seed][test] = fusion_features(cache[key],valid)
        root_oof = top(torch.stack([x[:,1,1:4] for x in inner.values()]).mean(0).numpy())
        cascade_x,_ = frame(rows,mode,root_oof)
        result = []
        for seed in SEEDS:
            key = (mode,ids,seed)
            if key not in cache:
                cache[key] = {t:fit(packed,y,(t,),seed) for t in TASKS}
            result.append((cache[key],fit(packed,y,TASKS,seed),fit_meta(inner[seed],y,seed),
                           fit(cascade_x,y,("impact",),seed,True)))
    return result


@torch.no_grad()
def predict(rows,mode,bundle):
    packed,_ = frame(rows,mode)
    p0 = [independent(state[0],packed) for state in bundle]
    result = {"P0":prior.ensemble(p0),
              "P2":prior.ensemble([output(state[1],packed,TASKS) for state in bundle]),
              "P3":prior.ensemble([fusion_scores(state[2],fusion_features(state[0],packed)) for state in bundle])}
    cascade_x,_ = frame(rows,mode,top(result["P0"]["root"]))
    result["cascade"] = dict(result["P0"])
    result["cascade"]["impact"] = prior.ensemble(
        [output(state[3],cascade_x,("impact",)) for state in bundle])["impact"]
    return result


def references(rows, train, root_predictions):
    stats = {c:Counter(r["candidates"].index(r["root_uid"]) for r in train if r["cohort"]==c)
             for c in ("v4","v5")}
    pooled = stats["v4"] + stats["v5"]
    roots, trivial, bfs, reach, oracle, composed, fault = [],[],[],[],[],[],[]
    for row,selected in zip(rows,root_predictions):
        c,d = row["candidates"],row["downstream"]
        sample = phases(row)
        degraded = {n for n,v in sample[1].items() if v and n in d}
        links = [(e["source"],e["target"]) for e in row["dependency_edges"]]
        match = np.asarray([{t for s,t in links if s==candidate}==degraded for candidate in c],dtype=float)
        trivial.append(match)
        counts = stats[row["cohort"]] or pooled
        roots.append([counts[i]-i*1e-6 for i in range(3)])
        distances = reachable(links,c[selected]) if selected>=0 else {}
        oracle_dist = reachable(links,row["root_uid"])
        rule_root = int(top(match[None])[0])
        rule_dist = reachable(links,c[rule_root]) if rule_root>=0 else {}
        reach.append([int(n in distances) for n in d])
        bfs.append([.5**distances[n] if n in distances else 0. for n in d])
        oracle.append([.5**oracle_dist[n] if n in oracle_dist else 0. for n in d])
        composed.append([int(n in rule_dist) for n in d])
        fault.append([int(any(v for n,v in view.items() if n in d)) for view in sample])
    return {"root":{"conditional_prior":np.asarray(roots),"trivial":np.asarray(trivial)},
            "impact":{"BFS_predicted_root":np.asarray(bfs),"trivial":np.asarray(reach),
                      "BFS_oracle_diagnostic":np.asarray(oracle),"trivial_composed":np.asarray(composed),
                      "prevalence":np.zeros_like(bfs,dtype=float)},
            "fault":{"trivial":np.asarray(fault)}}


def paired(task,y,scores,groups):
    families = [np.flatnonzero(groups==f) for f in sorted(set(groups))]
    n = len(families)
    rng = np.random.default_rng(1305)
    draws = Counter(tuple(np.bincount(d,minlength=n)) for d in rng.integers(n,size=(2000,n)))
    pairs = [("cascade.graph",m) for m in scores if m!="cascade.graph"]
    pairs += [(f"{m}.graph",f"{m}.{control}") for m in METHODS[:3] for control in MODES[1:]]
    pairs += [("P0.graph","P2.graph"),("P0.graph","P3.graph")]
    dist = {f"{a} minus {b}":{metric:[] for metric in METRICS[task]} for a,b in pairs}
    for weights, count in draws.items():
        ids = np.concatenate([np.tile(f,w) for f,w in zip(families,weights) if w])
        result = {name:prior.metrics(task,y[ids],s[ids]) for name,s in scores.items()}
        for a,b in pairs:
            for name in METRICS[task]:
                dist[f"{a} minus {b}"][name].extend([result[a][name]-result[b][name]]*count)
    return {"point":{name:prior.metrics(task,y,s) for name,s in scores.items()},
            "paired_ci95":{pair:{k:np.quantile(v,[.025,.975]).tolist() for k,v in by_metric.items()}
                           for pair,by_metric in dist.items()} if n>1 else {},
            "families":n}


def chain(y,s):
    fault = s["fault"][:,1]>=0
    correct = top(s["root"]) == y["root"]
    ap = np.asarray([average_precision_score(target,score) for target,score in zip(y["impact"],s["impact"])])
    impact = ap > CASCADE_AP
    both = fault & correct
    all_pass = both & impact
    count = int(both.sum())
    return {"n":len(fault),"fault_detected":int(fault.sum()),"false_alerts":int((s["fault"][:,0]>=0).sum()),
            "root_correct":int(correct.sum()),"impact_pass":int(impact.sum()),"fault_and_root":count,
            "all_three":int(all_pass.sum()),"all_three_rate":float(all_pass.mean()),
            "root_given_detected":float(count/fault.sum()) if fault.any() else None,
            "impact_given_first_two":float(all_pass.sum()/count) if count else None}


def chain_comparison(y,outputs,ref,groups):
    rule = {"fault":2.*ref["fault"]["trivial"]-1.,
            "root":ref["root"]["trivial"],"impact":ref["impact"]["trivial_composed"]}
    alternatives = {**outputs,"trivial":rule}
    points = {name:chain(y,s) for name,s in alternatives.items()}
    families = [np.flatnonzero(groups==f) for f in sorted(set(groups))]
    if len(families)<2:
        return {"point":points,"paired_ci95":{}}
    rates = {}
    for name,s in alternatives.items():
        rates[name] = np.asarray([chain({k:v[ix] for k,v in y.items()},
                                       {k:v[ix] for k,v in s.items()})["all_three"] for ix in families])
    rng = np.random.default_rng(1305)
    draws = rng.integers(len(families),size=(2000,len(families)))
    denominator = np.asarray([len(f) for f in families])[draws].sum(1)
    ci = {name:np.quantile((rates["graph"]-r)[draws].sum(1)/denominator,[.025,.975]).tolist()
          for name,r in rates.items() if name!="graph"}
    return {"point":points,"paired_ci95":ci}


def score(rows, outputs, ref):
    _, target = frame(rows,"graph")
    y = {k:v.numpy() for k,v in target.items()}
    cohorts = np.asarray([r["cohort"] for r in rows])
    groups = np.asarray([r["family"] for r in rows])
    result = {}
    for scope in ("pooled","v4","v5"):
        ids = np.flatnonzero((cohorts==scope) if scope!="pooled" else np.ones(len(rows),dtype=bool))
        if not len(ids):
            continue
        yy = {k:v[ids] for k,v in y.items()}
        result[scope] = {
            "rows":len(ids),"families":dict(Counter(groups[ids])),
            "graph_provenance":"tier-A","random_root":{"Hit@1":1/3,"MRR":11/18},
            "tasks":{t:paired(t,yy[t],{**{k:v[t][ids] for k,v in outputs.items()},
                                      **{k:v[ids] for k,v in ref[t].items()}},groups[ids]) for t in TASKS},
            "chain":chain_comparison(yy,{m:{k:v[ids] for k,v in outputs[f"cascade.{m}"].items()} for m in MODES},
                                     {t:{k:v[ids] for k,v in ps.items()} for t,ps in ref.items()},groups[ids]),
        }
    return result


def encode(bundle):
    return [{"base":{t:m.state_dict() for t,m in p.items()},
             "joint":j.state_dict(),"meta":f.state_dict(),"cascade":c.state_dict()} for p,j,f,c in bundle]


def decode(bundle):
    def restore(model,state):
        model.load_state_dict(state)
        return model.eval()
    return [({t:restore(make((t,)),s["base"][t]) for t in TASKS},restore(make(TASKS),s["joint"]),
             restore(fusion_net(),s["meta"]),
             restore(make(("impact",),True),s["cascade"])) for s in bundle]


def train():
    p, digest = policy()
    rows = development(p)
    group = np.asarray([r["family"] for r in rows])
    RUN.mkdir()
    outputs, refs, cache = {}, {}, {}
    for family in sorted(set(group)):
        ids = np.flatnonzero(group==family)
        fit_rows = [r for r in rows if r["family"]!=family]
        test = [rows[i] for i in ids]
        for mode in MODES:
            result = predict(test,mode,fit_bundle(fit_rows,mode,cache))
            for method, predictions in result.items():
                target = outputs.setdefault(f"{method}.{mode}",{})
                for task, values in predictions.items():
                    target.setdefault(task,np.empty((len(rows),*values.shape[1:])))[ids] = values
        reference = references(test,fit_rows,top(outputs["cascade.graph"]["root"][ids]))
        for task, baselines in reference.items():
            for name, prediction in baselines.items():
                refs.setdefault(task,{}).setdefault(name,np.empty((len(rows),*prediction.shape[1:])))[ids] = prediction
        print(f"LOFO complete: {family} ({len(ids)} incidents)",flush=True)
    summary = score(rows,outputs,refs)
    write_json(RUN/"dev_metrics.json",{"a4_sha256":digest,"generated_at":now().isoformat(),"strata":summary,
                                      "kind":"NOT RUN","gnn3":"NOT RUN","rounds_per_tool":1,"P3_rounds":2})
    hashes = {}
    for mode in MODES:
        path = RUN/f"all-dev-{mode}.pt"
        torch.save(encode(fit_bundle(rows,mode,cache)),path)
        hashes[path.name] = prior.digest(path)
    write_json(RUN/"refit.json",{"a4_sha256":digest,"trained_at":now().isoformat(),"dev_rows":len(rows),
                                "checkpoints":hashes,"evaluator_sha256":prior.digest(Path(__file__))})


def exclusive(path, doc):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(doc,stream,indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def freeze():
    prior.window()
    _, digest = policy()
    refit = json.loads((RUN/"refit.json").read_bytes())
    if refit["a4_sha256"]!=digest or refit["evaluator_sha256"]!=prior.digest(Path(__file__)):
        raise ValueError("A4 pre-freeze provenance mismatch")
    for name, expected in refit["checkpoints"].items():
        if prior.digest(RUN/name)!=expected:
            raise ValueError("A4 checkpoint mismatch")
    exclusive(RUN/"FREEZE.json",{"at":now().isoformat(),"refit":refit,"configuration_sha256":digest,
                                 "p3_correction_sha256":prior.digest(AMENDMENT.with_name("preregistered_A4_p3_correction.json")),
                                 "dev_metrics_sha256":prior.digest(RUN/"dev_metrics.json")})


def evaluate_once(cohort):
    prior.window()
    prior.check_resources()
    p,digest = policy()
    frozen = json.loads((RUN/"FREEZE.json").read_bytes())
    if frozen["configuration_sha256"]!=digest or frozen["refit"]["evaluator_sha256"]!=prior.digest(Path(__file__)):
        raise ValueError("A4 freeze integrity error")
    if cohort=="v4" and (prior.RUN/"OPENED.json").exists():
        raise FileExistsError("A3 already opened v4")
    bundles = {}
    for mode in MODES:
        filename = f"all-dev-{mode}.pt"
        if prior.digest(RUN/filename)!=frozen["refit"]["checkpoints"][filename]:
            raise ValueError("A4 frozen checkpoint mismatch")
        bundles[mode] = decode(torch.load(RUN/filename,map_location="cpu",weights_only=True))
    train_rows = development(p)
    exclusive(RUN/f"OPENED-{cohort}.json",{"at":now().isoformat(),"cohort":cohort,
                                           "freeze_sha256":prior.digest(RUN/"FREEZE.json")})
    rows = records(cohort,"sealed")
    if len(rows)!={"v4":108,"v5":30}[cohort]:
        raise ValueError("Holdout count differs")
    outputs = {f"{m}.{mode}":s for mode in MODES for m,s in predict(rows,mode,bundles[mode]).items()}
    ref = references(rows,train_rows,top(outputs["cascade.graph"]["root"]))
    write_json(RUN/f"holdout-{cohort}.json",{"completed_at":now().isoformat(),"strata":score(rows,outputs,ref)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","freeze","v4","v5"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action=="train":
        while now().time()<at(12):
            time.sleep(2)
        train()
    elif args.action=="freeze":
        freeze()
    else:
        evaluate_once(args.action)


if __name__=="__main__":
    main()
