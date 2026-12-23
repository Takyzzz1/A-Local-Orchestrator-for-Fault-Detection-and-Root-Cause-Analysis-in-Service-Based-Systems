"""Compare RF, MLP, GATv2 and relation-aware GCN on the resolver remainder."""
import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from audit_gnn0_bundle_family_cv import forest
from compare_gnn0_dkg_neighbor_context import RELATIONS, count_target_context, frame_graph
from run_dec04_gnn0_resolver import DATASET, SEEDS, STATUS, classification, make_features, protocol_folds, resolver_inputs
from train_gnn0_dkg_structural_adapter import pointer_get, structural_shape
from train_gnn0_dkg_telemetry_adapter import row_features
from logrca.training.gnn0_frozen import Attention

HARD = {"Certificate","Application","Task","Job","Container","CronJob"}


@dataclass
class Graph:
    x: torch.Tensor
    edges: torch.Tensor
    rel: torch.Tensor
    targets: torch.Tensor


def structural_frames(rows):
    traces, output, contexts = {}, [], []
    verified = json.loads((DATASET/"runs/dec04-freeze-lineage-v1/before.json").read_bytes())
    for row in rows:
        target = row["target_entity_id"]
        base = []
        ctx = []
        path = DATASET.parent/row["source_bundle"]/row["source_file"]
        if path not in traces:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != verified[f"results/{row['source_bundle']}/{path.name}"]:
                raise ValueError("Source changed since capture")
            traces[path] = json.loads(raw)
        for w in row["windows"]:
            frame = pointer_get(traces[path],w["source_pointer"])
            if not isinstance(frame,dict):
                frame = {}
            if "available_at" in frame and frame["available_at"] >= w["cutoff"]:
                raise ValueError("Late source frame")
            objects = frame.get("objects",[])
            nodes, edges = frame_graph(objects)
            ctx.append(count_target_context(target,nodes,edges))
            all_nodes = {o["uid"]:o for o in objects if isinstance(o,dict) and isinstance(o.get("uid"),str)}
            all_nodes.setdefault(target,{})
            base.append((all_nodes,edges,target))
        output.append(base)
        contexts.append(ctx)
    return output,contexts


def graph_records(frames, fit):
    vocab = sorted(set().union(*(structural_shape(obj)[0] for i in fit
                                for nodes,_,_ in frames[i] for obj in nodes.values())))
    result = []
    for item in frames:
        x, edges, rel, targets = [], [], [], []
        for nodes, links, target in item:
            indices = {uid:len(x)+j for j,uid in enumerate(nodes)}
            for uid,obj in nodes.items():
                paths,counts = structural_shape(obj)
                x.append([float(p in paths) for p in vocab]+[float(np.log1p(c)) for c in counts]+
                         [float(bool(obj.get("namespace"))),float(np.log1p(len(obj.get("owners") or []))),float(bool(obj))])
            targets.append(indices[target])
            for a,b,relation in links:
                if a==b:
                    continue
                idx = RELATIONS.index(relation)
                edges.extend(((indices[a],indices[b]),(indices[b],indices[a])))
                rel.extend((idx,idx+len(RELATIONS)))
        result.append(Graph(torch.tensor(x,dtype=torch.float32),torch.tensor(edges,dtype=torch.long).reshape(-1,2).T,
                            torch.tensor(rel,dtype=torch.long),torch.tensor(targets,dtype=torch.long)))
    return result


class RelationalLayer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.root = nn.Linear(width,width)
        self.relations = nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(2*len(RELATIONS)))

    def forward(self,x,edges,relation):
        y = self.root(x)
        for j,layer in enumerate(self.relations):
            src,dst = edges[:,relation==j]
            if len(src):
                message = layer(x[src])
                counts = torch.bincount(dst,minlength=len(x)).clamp_min(1)
                y = y.index_add(0,dst,message/counts[dst,None])
        return torch.nn.functional.elu(y)


class StructureModel(nn.Module):
    def __init__(self, tab_width, node_width, nclasses, mode):
        super().__init__()
        self.mode = mode
        if mode != "mlp":
            self.encoder = nn.Linear(node_width,24)
            layers = Attention(24,2) if mode=="gatv2" else RelationalLayer(24)
            second = Attention(24,2) if mode=="gatv2" else RelationalLayer(24)
            self.layers = nn.ModuleList((layers,second))
        self.head = nn.Sequential(nn.Linear(tab_width+(24 if mode!="mlp" else 0),48),
                                  nn.LayerNorm(48),nn.ELU(),nn.Linear(48,nclasses))

    def forward(self,x,graphs):
        if self.mode == "mlp":
            return self.head(x)
        offsets = np.cumsum([0]+[len(g.x) for g in graphs[:-1]])
        nodes = self.encoder(torch.cat([g.x for g in graphs])).relu()
        edges = torch.cat([g.edges+int(o) for g,o in zip(graphs,offsets)],dim=1)
        rel = torch.cat([g.rel for g in graphs])
        for layer in self.layers:
            update = layer(nodes,edges) if self.mode=="gatv2" else layer(nodes,edges,rel)
            nodes = (nodes + update)*0.70710678
        targets = torch.stack([g.targets+int(o) for g,o in zip(graphs,offsets)])
        return self.head(torch.cat((x,nodes[targets].mean(dim=1)),dim=1))


def neural(mode,x,graphs,y,fit,hold,seed,c):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.asinh(torch.as_tensor(x,dtype=torch.float32))
    labels = torch.as_tensor(y)
    model = StructureModel(x.shape[1],graphs[0].x.shape[1],c,mode)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    unseen = torch.tensor(~np.isin(np.arange(c),y[fit]))
    for _ in range(12):
        order = rng.permutation(fit)
        for start in range(0,len(order),32):
            ids = order[start:start+32]
            optimizer.zero_grad()
            logits = model(x[ids],[graphs[i] for i in ids]).masked_fill(unseen,-1e6)
            nn.functional.cross_entropy(logits,labels[ids]).backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        probs = []
        for start in range(0,len(hold),64):
            ids = hold[start:start+64]
            probs.append(model(x[ids],[graphs[i] for i in ids]).masked_fill(unseen,-1e6).softmax(1))
    return torch.cat(probs).numpy()


def hard_class_evidence(rows,frames):
    from collections import defaultdict

    stats=defaultdict(Counter)
    signature=defaultdict(list)
    for row,history in zip(rows,frames,strict=True):
        cls=row["target_entity_class"]
        if cls not in HARD:
            continue
        present=any(bool(nodes[target]) for nodes,_,target in history)
        edge=any(a==target or b==target for _,links,target in history for a,b,_ in links if a!=b)
        stats[cls].update(rows=1,present=int(present),spec=int(bool(row["structural_paths"])),target_edge=int(edge))
        if not present and not edge:
            signature[(row["group_id"],tuple(row_features(row)))].append(cls)
    collisions=Counter(c for classes in signature.values() if len(set(classes))>1 for c in classes)
    return {"status":STATUS,
            "protocol":"Deterministic exact-UID inventory of all 1,400 histories. Collision compares all own-telemetry inputs within group when the target object and its incident edges are absent.",
            "source_graph_structure":stats,"indistinguishable_rows_by_class":collisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="dec04-gnn0-structure-v1")
    parser.add_argument("--hard-evidence-only",action="store_true")
    args = parser.parse_args()
    out = DATASET/"runs"/args.name
    if out.exists() or out.parent != DATASET/"runs":
        raise ValueError("Choose a fresh run")
    rows,classes,y,groups,_,_,union,_ = resolver_inputs()
    missing = union<0
    torch.set_num_threads(1)
    frames,ctx = structural_frames(rows)
    if args.hard_evidence_only:
        out.mkdir()
        (out/"report.json").write_text(json.dumps(hard_class_evidence(rows,frames),indent=2,ensure_ascii=False)+"\n",
                                       encoding="utf-8")
        return
    relation_counts = Counter(rel for item in frames for _,edges,_ in item for _,_,rel in edges)
    report = {"status":STATUS,"seeds":SEEDS,"epochs":12,"classes":classes,"relations":dict(relation_counts),
              "split":"Same outer folds as resolver; both training and scored rows restricted to resolver abstentions.",
              "inputs":"Own telemetry, cutoff spec-key paths/counts, namespace-present/owner counts, neighbor-kind context. Graph nodes use no kind/locator. Owner, parent and ready-endpoint typed edges; reverse relationships retained.",
              "limits":"Missing exact target produces isolated placeholder. Lack of a supported class in fit is reported separately from classifier errors on supported classes.",
              "results":{}}
    modes = ["rf","mlp","gatv2"]+(["rgcn"] if relation_counts else [])
    for protocol,folds in protocol_folds(rows).items():
        seen = np.zeros(len(y),dtype=bool)
        preds = {mode:np.full(len(y),-1) for mode in modes}
        scored = []
        folds_report = []
        for fit,hold in folds:
            fit,hold = fit[missing[fit]],hold[missing[hold]]
            if not len(hold):
                continue
            if not len(fit):
                continue
            scored.extend(hold)
            seen[hold] = np.isin(y[hold],y[fit])
            design,_,_ = make_features(rows,ctx,fit)
            x = design["base_plus_neighbor"]
            graph = graph_records(frames,fit)
            fold_record = {"bundles":sorted({rows[i]["source_bundle"] for i in hold}),
                           "fit_rows":len(fit),"hold_rows":len(hold),
                           "absent_classes":[classes[j] for j in np.unique(y[hold]) if j not in y[fit]],
                           "seed_accuracy":{}}
            for mode in modes:
                pp = np.zeros((len(SEEDS),len(hold),len(classes)))
                for j,seed in enumerate(SEEDS):
                    if mode=="rf":
                        model = forest(seed).fit(x[fit],y[fit])
                        pp[j][:,model.classes_] = model.predict_proba(x[hold])
                    else:
                        pp[j] = neural(mode,x,graph,y,fit,hold,seed,len(classes))
                preds[mode][hold] = pp.mean(0).argmax(1)
                fold_record["seed_accuracy"][mode]=dict(zip(SEEDS,(pp.argmax(2)==y[hold]).mean(1).tolist()))
            folds_report.append(fold_record)
        ids = np.array(scored,dtype=int)
        hard = np.isin(y,[classes.index(k) for k in HARD])
        slices={"all_unresolved":ids,"classes_seen":ids[seen[ids]],"six_hard_classes":ids[hard[ids]],
                "six_hard_classes_seen":ids[hard[ids]&seen[ids]]}
        report["results"][protocol] = {"folds":folds_report,"slices":{
            name: {mode:classification(y[ix],p[ix],classes,groups[ix]) for mode,p in preds.items()}
            for name,ix in slices.items() if len(ix)}}
        print(protocol,len(ids),flush=True)
    out.mkdir()
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
