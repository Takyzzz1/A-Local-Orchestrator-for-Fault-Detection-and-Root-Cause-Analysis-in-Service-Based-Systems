"""Development-only DKG distances and exact replay of legacy GNN0 walk lengths."""
import csv
import hashlib
import json
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from replay_rcaeval_blind_dev import BASE, SOURCE, PHASE
import run_rcaeval_phase_a_followup as phase

ROOT = Path("runs/rcaeval-v2/depth-audit")
EXPERIMENT = Path("experiments/depth-audit")
SEEDS = (1305, 1306, 1307)


def distance(nodes, edges, origin, reverse=False, undirected=False):
    adjacency = {n:set() for n in nodes}
    for u,v in edges:
        if u not in adjacency or v not in adjacency:
            raise ValueError("Edge outside the registered catalog")
        a,b=(v,u) if reverse else (u,v)
        adjacency[a].add(b)
        if undirected:
            adjacency[b].add(a)
    dist={origin:0}
    queue=deque([origin])
    while queue:
        u=queue.popleft()
        for v in adjacency[u]-dist.keys():
            dist[v]=dist[u]+1
            queue.append(v)
    return dist


def graph_stats(nodes,edges):
    pair=set(edges)
    return dict(nodes=len(nodes),edges=len(pair),sinks=len(set(nodes)-{u for u,_ in pair}),
                diameter_directed=max(max(distance(nodes,pair,n).values()) for n in nodes),
                diameter_undirected=max(max(distance(nodes,pair,n,undirected=True).values()) for n in nodes))


def legacy_lengths(edges,n,p,q,seed):
    """Replay the neighbor order, RNG and transitions of locked contexts()."""
    neighbors=[[] for _ in range(n)]
    touch=[set() for _ in range(n)]
    for u,v in edges:
        neighbors[u].append(v)
        touch[u].add(v)
        touch[v].add(u)
    rng=np.random.default_rng(seed)
    lengths=[]
    for start in range(n):
        for _ in range(48):
            walk=[start]
            for _ in range(12):
                at=walk[-1]
                choices=neighbors[at]
                if not choices:
                    break
                if len(walk)==1:
                    nxt=choices[rng.integers(len(choices))]
                else:
                    prior=walk[-2]
                    cdf=np.cumsum([1/p if v==prior else 1 if v in touch[prior] else 1/q for v in choices],dtype=float)
                    nxt=choices[np.searchsorted(cdf/cdf[-1],rng.random(),side="right")]
                walk.append(nxt)
            lengths.append(len(walk)-1)
    return lengths


def distribution(values):
    a=np.asarray(values)
    return dict(n=len(a),mean=float(a.mean()),p10=float(np.quantile(a,.1)),median=float(np.median(a)),
                p90=float(np.quantile(a,.9)),p_under3=float(np.mean(a<3)))


def csv_write(name,rows):
    with (ROOT/name).open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked_inputs():
    for name in ("PREREG.md","INPUTS.sha256"):
        path=ROOT/name
        assert subprocess.check_output(["git","show",f"HEAD:{path.as_posix()}"])==path.read_bytes()
    for row in (ROOT/"INPUTS.sha256").read_text().splitlines():
        hash_,file=row.split(maxsplit=1)
        if digest(Path(file))!=hash_:
            raise ValueError(f"Changed registered input: {file}")


def main():
    checked_inputs()
    ROOT.mkdir(exist_ok=True)
    EXPERIMENT.mkdir(exist_ok=True)
    seal=phase.pilot.common.manifest(SOURCE)
    key=phase.pilot.common.verified(SOURCE,seal,"scorer-key").read_bytes()
    folds=json.loads((PHASE/"SPLITS.json").read_bytes())["folds"]
    wanted={c for f in folds for k in ("fit","val") for c in f[k]}
    targets={r["case"]:r for r in map(json.loads,(BASE/"gnnp-v2/A1_TARGETS.jsonl").read_text(encoding="utf-8").splitlines()) if r["case"] in wanted}
    if set(targets)!=wanted:
        raise ValueError("Missing dev targets")
    aliases=defaultdict(dict)
    with (BASE/"gnn0-clean-dev/IDENTITY_AUDIT.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["canonical"]:
                aliases[r["system"]][r["raw"]]=r["canonical"]
    roster=defaultdict(set)
    with (BASE/"gnn0-clean-dev/CLEAN_IDENTITIES.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            roster[r["system"]].add(r["canonical"])
    union=defaultdict(set)
    summaries,pairs=[],[]

    def emit(corpus,c,s,f,nodes,edges,root,affected):
        fw=distance(nodes,edges,root)
        uw=distance(nodes,edges,root,undirected=True)
        affected=set(affected)-{root}
        summaries.append(dict(corpus=corpus,case=c,system=s,family=f,**graph_stats(nodes,edges),
                              affected=len(affected),reachable_directed=sum(n in fw for n in affected),
                              reachable_undirected=sum(n in uw for n in affected),
                              max_hop_directed=max((fw[n] for n in affected if n in fw),default=None),
                              max_hop_undirected=max((uw[n] for n in affected if n in uw),default=None)))
        pairs.extend(dict(corpus=corpus,case=c,system=s,family=f,node=n,directed=fw.get(n),
                          undirected=uw.get(n)) for n in sorted(affected))

    for c,r in sorted(targets.items()):
        g=json.loads(phase.pilot.common.verified(SOURCE,seal,f"graphs/{c}.json").read_bytes())
        ids=g["nodes"]
        edges=[(u,v) for u,v,*_ in g["edges"]]
        affected=[node["node"] for node in r["targets"] if 1 in node["labels"]]
        emit("RCAEval",c,r["system"],r["family"],ids,edges,r["oracle"],affected)
        mapping={phase.pilot.common.opaque(key,f"{c}:{raw}"):v for raw,v in aliases[r["system"]].items()
                 if v in roster[r["system"]]}
        union[r["system"]].update((mapping[u],mapping[v]) for u,v in edges if u in mapping and v in mapping and mapping[u]!=mapping[v])
    for directory,expected in ((Path("results/logrca-t2-v2/dev"),108),(Path("results/logrca-phase4x-v5/dev"),60)):
        files=sorted(directory.glob("*.json"))
        assert len(files)==expected
        for path in files:
            r=json.loads(path.read_bytes())
            assert r["split"]=="dev" and r["edges_available_at"]<=r["prediction_cutoff"]
            e=[(x["source"],x["target"]) for x in r["dependency_edges"]]
            nodes=sorted(set(r["candidates"]+r["downstream"])|{n for p in e for n in p})
            emit("Corpus B",r["incident_id"],"sandbox",r["family"],nodes,e,r["root_uid"],
                 [n for n in r["downstream"] if r["impact_by_uid"][n]==1])
    csv_write("CASES.csv",summaries)
    csv_write("ROOT_IMPACT_HOPS.csv",pairs)
    walk=[]
    graphs={}
    for s in sorted(roster):
        ids=sorted(roster[s])
        ids_map={n:i for i,n in enumerate(ids)}
        edges=[(ids_map[u],ids_map[v]) for u,v in sorted(union[s])]
        graphs[s]=dict(ids=ids,edges=edges)
        for p,q in ((1.,1.),(.5,2.),(2.,.5)):
            for seed in SEEDS:
                ds=legacy_lengths(edges,len(ids),p,q,seed)
                walk.append(dict(system=s,p=p,q=q,seed=seed,**distribution(ds)))
    csv_write("LEGACY_WALK.csv",walk)
    with (ROOT/"P2_GRAPHS.json").open("x",encoding="utf-8") as f:
        json.dump(graphs,f,indent=2)
    groups=[]
    for corpus in ("RCAEval","Corpus B"):
        current=[r for r in summaries if r["corpus"]==corpus]
        for key in ("system","family"):
            for g in ["all",*sorted({r[key] for r in current})]:
                cases=[r for r in current if g=="all" or r[key]==g]
                for direct in ("directed","undirected"):
                    values=[r[f"max_hop_{direct}"] for r in cases if r["affected"]]
                    known=np.asarray([v for v in values if v is not None])
                    groups.append(dict(corpus=corpus,group_by=key,group=g,direction=direct,cases=len(cases),
                                       nodes_median=float(np.median([r["nodes"] for r in cases])),
                                       edges_median=float(np.median([r["edges"] for r in cases])),
                                       sinks_median=float(np.median([r["sinks"] for r in cases])),
                                       diameter_median=float(np.median([r[f"diameter_{direct}"] for r in cases])),
                                       affected_cases=len(values),reachable_cases=len(known),
                                       any_unreachable=sum(r[f"reachable_{direct}"]<r["affected"] for r in cases),
                                       le1=int(sum(known<=1)),le2=int(sum(known<=2)),le3=int(sum(known<=3)),ge4=int(sum(known>=4))))
    csv_write("GROUPS.csv",groups)
    # Use the directed 90th percentile across measurable RCAEval root–impact pairs.
    directed=[r["directed"] for r in pairs if r["corpus"]=="RCAEval" and r["directed"] is not None]
    k=int(np.quantile(directed,.9,method="higher"))
    with (ROOT/"DEPTH.json").open("x",encoding="utf-8") as f:
        json.dump(dict(k_star=max(1,k),ra_rows=len(wanted),corpus_b_rows=168,pairs=len(directed)),f,indent=2)
    with (EXPERIMENT/"AUDIT_OUTPUTS.sha256").open("x",encoding="ascii",newline="\n") as f:
        for p in sorted(ROOT.glob("*")):
            if p.suffix in {".csv",".json"}:
                f.write(f"{digest(p)}  {p.as_posix()}\n")


if __name__=="__main__":
    main()
