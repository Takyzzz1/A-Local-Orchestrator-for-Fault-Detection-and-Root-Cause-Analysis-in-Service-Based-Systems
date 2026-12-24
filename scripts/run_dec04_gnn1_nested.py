"""Bundle-held-out GNN1 with inner CV, cutoff deltas and calibrated OOF thresholds."""
import argparse
import json
from dataclasses import replace

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from run_dec04_gnn0_resolver import STATUS, protocol_folds
from run_gnn1_signal_vs_artifact import (
    CONTEXT_GROUPS, DATASET, PRE_FEATURES, RATES, SEEDS, DynamicEntityAnomalyModel,
    batch, build_gnn1_data, features, metrics, threshold,
)

CONFIGS = (
    {"lr": .001, "hidden": 24, "weight": 1., "batch": 16},
    {"lr": .003, "hidden": 32, "weight": 1.5, "batch": 32},
    {"lr": .0005, "hidden": 48, "weight": 2., "batch": 8},
)
MODES = ("full", "no_context", "telemetry_only", "telemetry_plus_cutoff_timing")
MAX_EPOCH = 16
PATIENCE = 4


def load():
    source = json.loads((DATASET/"report.json").read_bytes())
    classes = sorted(set(source["classes"])-{"Host"})
    data, _, approvals, _, _ = build_gnn1_data(DATASET,classes)
    rows = [item for split in ("train","validation") for item,_ in approvals if item["split"]==split]
    records = data["train"]+data["validation"]
    assert len(rows)==len(records)==1400
    contexts_begin = len(source["model_feature_columns"])+len(PRE_FEATURES)
    context_width = sum(map(len,CONTEXT_GROUPS.values()))
    offsets = (contexts_begin+np.cumsum([0]+[len(c) for c in CONTEXT_GROUPS.values()]))[:-1]
    histories = [h for h,_,_ in records]
    assert len(histories[0][0].node_features[0]) >= contexts_begin+context_width
    context = np.array([any(bool((f.node_features[f.target_rows[0],offsets]<.5).any()) for f in h)
                        for h in histories])
    return rows,histories,np.array([int(y) for _,y,_ in records]),context,len(source["model_feature_columns"])


def own_series(history):
    return torch.stack([frame.node_features[frame.target_rows] for frame in history])


def temporal_floor(histories,fit,base_width):
    differences = []
    for i in fit:
        own = own_series(histories[i])[:2,:,:base_width]
        both = (own[1,:,1::2]>0)&(own[0,:,1::2]>0)
        diff = (own[1,:,::2]-own[0,:,::2]).abs()
        differences.append(torch.where(both,diff,torch.nan))
    scale = torch.nanmedian(torch.cat(differences),dim=0).values
    return torch.nan_to_num(scale,nan=.02).clamp_min(.02)


def prepare(history, row, base_width, floor, mode, *, candidate_ids=None):
    prefix = base_width+len(PRE_FEATURES)
    width = prefix+sum(map(len,CONTEXT_GROUPS.values())) if mode=="full" else prefix
    cutoffs = [float(w["cutoff"]) for w in row["windows"]]
    targets = [row["target_entity_id"]] if candidate_ids is None else candidate_ids
    own = own_series(history)[:,:,:base_width]
    out = []
    for t,frame in enumerate(history):
        val = own[t,:,::2]
        observed = own[t,:,1::2]>0
        delta = torch.zeros_like(val)
        slope = torch.zeros_like(val)
        z = torch.zeros_like(val)
        if t:
            both = observed & (own[t-1,:,1::2]>0)
            delta = torch.where(both,val-own[t-1,:,::2],0.)
            slope = (delta/max(.001,cutoffs[t]-cutoffs[t-1])).clamp(-20,20)
            earlier = own[:t,:,::2]
            masks = own[:t,:,1::2]>0
            count = masks.sum(0)
            mean = (earlier*masks).sum(0)/count.clamp_min(1)
            sd = (((earlier-mean).square()*masks).sum(0)/count.clamp_min(1)).sqrt()
            z = torch.where(observed & (count>0),(val-mean)/torch.maximum(floor,sd),0.).clamp(-20,20)
        if mode=="no_context":
            # Early periodic telemetry remains; target-class scores and all six context blocks are absent.
            extra = torch.cat((delta,slope,z),dim=1)
        elif mode=="telemetry_plus_cutoff_timing":
            obs = row["windows"][t]["telemetry_by_entity"]
            timings = []
            for uid in targets:
                entry = obs.get(uid)
                if entry is not None and float(entry["observed_at"])>cutoffs[t]:
                    raise ValueError("Observation lies after cutoff")
                lag = max(0.,cutoffs[t]-float(entry["observed_at"])) if entry is not None else 0.
                gap = cutoffs[t]-cutoffs[t-1] if t else 0.
                timings.append([np.log1p(lag),np.log1p(max(gap,0)),float(entry is not None)])
            extra = torch.cat((delta,slope,z,torch.tensor(timings,dtype=val.dtype)),dim=1)
        else:
            extra = torch.cat((delta,slope,z),dim=1)
        if mode=="telemetry_only" or mode=="telemetry_plus_cutoff_timing":
            width = base_width
        x = frame.node_features.new_zeros((len(frame.node_features),extra.shape[1]))
        x[frame.target_rows] = extra
        out.append(replace(frame,node_features=torch.cat((frame.node_features[:,:width],x),dim=1)))
    return tuple(out)


def raw(model,histories,ids):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(batch([histories[i] for i in ids[j:j+32]])).numpy()
                               for j in range(0,len(ids),32)]).astype(float)


def train_model(histories,y,fit,held,seed,cfg,epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DynamicEntityAnomalyModel(histories[fit[0]][0].node_features.shape[1],hidden=cfg["hidden"])
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg["weight"]))
    best, best_epoch, curve, best_ap = None,0,[],-1.
    for epoch in range(1,epochs+1):
        model.train()
        order = rng.permutation(fit)
        running = 0.
        for j in range(0,len(order),cfg["batch"]):
            ix = order[j:j+cfg["batch"]]
            opt.zero_grad()
            obj = criterion(model(batch([histories[i] for i in ix])),torch.tensor(y[ix],dtype=torch.float32))
            obj.backward()
            opt.step()
            running += obj.item()*len(ix)
        record = {"epoch":epoch,"fit_loss":running/len(fit)}
        if held is not None:
            logits = raw(model,histories,held)
            values = y[held]
            record["inner_loss"] = float(np.mean(np.logaddexp(0,logits)-values*logits))
            record["inner_ap"] = float(average_precision_score(values,logits))
            if record["inner_ap"]>best_ap+1e-5:
                best_ap,best_epoch = record["inner_ap"],epoch
                best = {k:v.clone() for k,v in model.state_dict().items()}
            if epoch-best_epoch>=PATIENCE:
                curve.append(record)
                break
        curve.append(record)
    if best is not None:
        model.load_state_dict(best)
    return model,curve,best_epoch or epochs


def temperature(y, logits):
    def loss(t):
        z = logits/np.exp(t)
        return float(np.mean(np.logaddexp(0,z)-y*z))
    return float(np.exp(minimize_scalar(loss,bounds=(-3,3),method="bounded").x))


def prepare_fold(rows,histories,y,mode,base_width,fit,hold,inner, save=None):
    inner_data = []
    for a,b in inner:
        floor = temporal_floor(histories,a,base_width)
        local = {i:prepare(histories[i],rows[i],base_width,floor,mode) for i in np.r_[a,b]}
        inner_data.append((a,b,local,floor))
    tuning = []
    for cfg in CONFIGS:
        fold_results = []
        for a,b,local,_ in inner_data:
            _,curve,best = train_model(local,y,a,b,SEEDS[0],cfg,MAX_EPOCH)
            fold_results.append({"best_epoch":best,"curve":curve,"inner_ap":curve[best-1]["inner_ap"]})
        tuning.append({"config":cfg,"folds":fold_results,"mean_inner_ap":float(np.mean([r["inner_ap"] for r in fold_results]))})
    selected = max(tuning,key=lambda t:t["mean_inner_ap"])
    epoch = int(round(np.median([f["best_epoch"] for f in selected["folds"]])))
    cfg = selected["config"]
    oof = np.zeros((len(SEEDS),len(y)))
    outer = np.zeros((len(SEEDS),len(hold)))
    refit_curves = []
    floor = temporal_floor(histories,fit,base_width)
    final_data = {i:prepare(histories[i],rows[i],base_width,floor,mode) for i in np.r_[fit,hold]}
    if save:
        saved = {"inner":[],"outer":[],"fit":fit.tolist(),"hold":hold.tolist(),"mode":mode,"config":cfg}
    for j,seed in enumerate(SEEDS):
        inner_models = []
        for a,b,local,inner_floor in inner_data:
            model,_,_ = train_model(local,y,a,None,seed,cfg,epoch)
            oof[j,b] = raw(model,local,b)
            if save:
                inner_models.append({"indices":b.tolist(),"floor":inner_floor,"state":model.state_dict()})
        model,curve,_ = train_model(final_data,y,fit,None,seed,cfg,epoch)
        outer[j] = raw(model,final_data,hold)
        refit_curves.append({"seed":seed,"curve":curve})
        if save:
            saved["inner"].append(inner_models)
            saved["outer"].append({"floor":floor,"state":model.state_dict()})
    avg = oof[:,fit].mean(0)
    t = temperature(y[fit],avg)
    cuts = [threshold(y[fit],expit(avg/t),rate) for rate in RATES]
    if save:
        saved["temperature"] = t
        saved["thresholds"] = cuts
        saved["oof_raw"] = torch.as_tensor(avg)
        saved["outer_raw"] = torch.as_tensor(outer.mean(0))
        torch.save(saved,save)
    p = expit(outer.mean(0)/t)
    metadata={"selected":cfg,"epoch":epoch,"tuning":tuning,"refit_learning_curves":refit_curves,
              "seed_heldout_ap":dict(zip(SEEDS,[float(average_precision_score(y[hold],z)) for z in outer])),
              "temperature":t,"thresholds":cuts}
    return p,cuts,metadata


def boot_binary(y,p,pred,ids,clusters):
    from run_dec04_gnn0_resolver import cluster_draws
    values = []
    def scores(ix):
        positive = y[ix] == 1
        if not positive.any() or positive.all():
            return None
        return [*metrics(y[ix],p[ix],[])[:2],*pred[ix][positive].mean(0),*pred[ix][~positive].mean(0)]
    for ix in cluster_draws(clusters[ids],reps=350):
        v = scores(ids[ix])
        if v is not None:
            values.append(v)
    return scores(ids), np.quantile(values,[.025,.975],axis=0).T.tolist() if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="dec04-gnn1-nested-v1")
    parser.add_argument("--only-family",action="store_true",help="Run exact leave-one-family-out instead of the primary and reference protocols")
    args = parser.parse_args()
    out = DATASET/"runs"/args.name
    if out.exists() or out.parent!=DATASET/"runs":
        raise ValueError("Choose a fresh run")
    torch.set_num_threads(1)
    rows,histories,y,context,base_width = load()
    groups=np.array([r["group_id"] for r in rows])
    bundles=np.array([r["source_bundle"] for r in rows])
    x=np.array([features(row) for row in rows])
    report={"status":STATUS,"seeds":SEEDS,"hyperparameter_search_seed":SEEDS[0],
            "protocol":"Pooled five-fold bundle GroupKFold, frozen Validation reference, optional leave-one-family-out. Inner two-fold Bundle GroupKFold of each outer Train only. Epoch from median early-stopping optimum, candidate configuration by mean inner AP.",
            "calibration":"Temperature fit to ensemble mean logits on OOF Train. Threshold from negatives on calibrated OOF Train, conservative tie handling. Held-out metrics pool fold-local threshold decisions; actual FAR reported separately.",
            "features":{"telemetry_only":"Measured durations/resource usage with observation masks plus causal within-row delta, elapsed-time slope and z-score versus earlier observed windows. Stable scale floor fit on outer/inner Train. Edges retained. The read/request measurements originate in the sandbox harness.",
                        "telemetry_plus_cutoff_timing":"Adds cutoff−observed_at, elapsed cutoff gap and availability flag, available at each window cutoff. Lag can represent observation freshness but both lag and gap reflect harness scheduling in this data. No prediction_time minus cutoff in learned GNNs.",
                        "full":"Telemetry with early periodic probe summaries and all six context blocks. No GNN0 class score or target kind/locator.",
                        "no_context":"Same as full with the six context blocks removed before fitting.",
                        "nonsemantic_rf":"Reference harness diagnostics: timing, counts, value summaries; not pure telemetry."},
            "ci":"350 bootstrap resamples by group and bundle, frozen scores; percentile 95%.",
            "orders":[[r["split"],r["group_id"],r["target_entity_id"],r["prediction_time"]] for r in rows],
            "results":{}}
    out.mkdir()
    for protocol,folds in protocol_folds(rows).items():
        if (protocol=="leave_family_out") != args.only_family:
            continue
        ids=np.concatenate([hold for _,hold in folds])
        p={mode:np.zeros(len(y)) for mode in (*MODES,"nonsemantic_rf")}
        pred={mode:np.zeros((len(y),2),dtype=bool) for mode in p}
        details=[]
        for j,(fit,hold) in enumerate(folds):
            inner=[(fit[a],fit[b]) for a,b in GroupKFold(2).split(fit,y[fit],bundles[fit])]
            fold={"fit_bundles":sorted(set(bundles[fit])),"hold_bundles":sorted(set(bundles[hold])),
                  "inner_hold_bundles":[sorted(set(bundles[b])) for _,b in inner],"models":{}}
            for mode in MODES:
                save=out/f"{protocol}-{j}-telemetry.pt" if mode=="telemetry_only" else None
                scores,cuts,meta=prepare_fold(rows,histories,y,mode,base_width,fit,hold,inner,save)
                p[mode][hold]=scores
                pred[mode][hold]=scores[:,None]>=cuts
                fold["models"][mode]=meta
                print(protocol,j,mode,meta["epoch"],flush=True)
            a,b=np.zeros((len(SEEDS),len(y))),np.zeros((len(SEEDS),len(hold)))
            for s,seed in enumerate(SEEDS):
                rf=lambda:RandomForestClassifier(300,min_samples_leaf=3,random_state=seed,n_jobs=1)
                for fit_i,hold_i in inner:
                    a[s,hold_i]=rf().fit(x[fit_i],y[fit_i]).predict_proba(x[hold_i])[:,1]
                b[s]=rf().fit(x[fit],y[fit]).predict_proba(x[hold])[:,1]
            score=b.mean(0)
            cuts=[threshold(y[fit],a[:,fit].mean(0),rate) for rate in RATES]
            p["nonsemantic_rf"][hold]=score
            pred["nonsemantic_rf"][hold]=score[:,None]>=cuts
            fold["models"]["nonsemantic_rf"]={"thresholds":cuts}
            details.append(fold)
        result={"folds":details,"models":{}}
        keys=("ap","auc","recall_far_1pct","recall_far_2_5pct","far_1pct","far_2_5pct")
        for mode,score in p.items():
            result["models"][mode]={}
            for label,ix in (("all",ids),("context",ids[context[ids]]),("no_context",ids[~context[ids]])):
                v,g=boot_binary(y,score,pred[mode],ix,groups)
                _,bci=boot_binary(y,score,pred[mode],ix,bundles)
                result["models"][mode][label]={"rows":len(ix),"metrics":dict(zip(keys,v)),
                                                "group_ci95":dict(zip(keys,g)),"bundle_ci95":dict(zip(keys,bci))}
        report["results"][protocol]=result
        (out/f"{protocol}.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
