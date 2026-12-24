"""Prepare case-local pre-injection graphs and isolated RCAEval evaluation targets."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from cryptography.fernet import Fernet

from rcaeval_disk_guard import check_resources

OB = "https://github.com/GoogleCloudPlatform/microservices-demo#architecture"
SS = "https://github.com/microservices-demo/microservices-demo/tree/master/deploy/kubernetes"
TT = "https://github.com/FudanSELab/train-ticket/tree/313886e99befb94be6cd45f085c98e0019f59829"
ROLES = {
    "OB": {
        "frontend": ("frontend/gateway", "storefront"), "adservice": ("business-service", "advertising"),
        "cartservice": ("business-service", "cart"), "checkoutservice": ("business-service", "checkout"),
        "currencyservice": ("business-service", "currency"), "emailservice": ("business-service", "notification"),
        "paymentservice": ("business-service", "payment"), "productcatalogservice": ("business-service", "catalog"),
        "recommendationservice": ("business-service", "recommendation"), "shippingservice": ("business-service", "shipping"),
        "redis-cart": ("datastore", "cart-store"), "loadgenerator": ("messaging/infra", "load-generation"),
    },
    "SS": {
        "front-end": ("frontend/gateway", "storefront"), "catalogue": ("business-service", "catalog"),
        "carts": ("business-service", "cart"), "orders": ("business-service", "order"),
        "user": ("business-service", "identity"), "payment": ("business-service", "payment"),
        "shipping": ("business-service", "shipping"), "queue-master": ("messaging/infra", "shipping-queue"),
        "rabbitmq": ("messaging/infra", "broker"), "carts-db": ("datastore", "cart-store"),
        "catalogue-db": ("datastore", "catalog-store"), "orders-db": ("datastore", "order-store"),
        "user-db": ("datastore", "identity-store"), "session-db": ("datastore", "session-store"),
    },
}
TT_ROLES = {
    "auth": "login", "user": "identity", "order": "order", "order-other": "order",
    "travel": "trip-search", "travel2": "trip-search", "route": "routing", "station": "station",
    "train": "train", "seat": "seat-allocation", "payment": "payment", "inside-payment": "payment",
    "basic": "reference-data", "food": "food-order", "station-food": "food-catalog",
    "train-food": "food-catalog", "ticket-office": "ticket-information", "price": "pricing",
    "preserve": "reservation", "preserve-other": "reservation", "cancel": "cancellation",
    "execute": "ticket-execution", "consign": "consignment", "consign-price": "pricing",
    "contacts": "contacts", "verification-code": "login", "assurance": "insurance",
    "security": "security", "notification": "notification", "travel-plan": "trip-planning",
    "route-plan": "trip-planning", "rebook": "rebooking", "voucher": "voucher",
    "wait-order": "wait-list", "news": "news",
}
ALIASES = {"OB": {"frontendservice": "frontend"}, "SS": {"front": "front-end"}, "TT": {}}
CHANNELS = ("rate", "error", "duration", "cpu", "memory", "disk", "network")
WINDOWS = {"reference": (-240, -180), "normal": (-120, -60), "early": (-60, 0)}
LATE = ((60, 90), (90, 120), (120, 150), (150, 180))
SPEC = {
    "windows_seconds_relative_to_injection": {**WINDOWS, "fault_label": [60, 120], "impact": LATE},
    "graph_cutoff": "shared snapshot at injection minus 60 seconds, strictly before the end of either input window; observed endpoints are matched within a trace and both must have completed before the snapshot",
    "gnn1": "prospective: normal input and normal label from -120:-60; fault label +60:+120, predicted from -60:0 only; capture-position baseline dev fitting only",
    "metrics": "group classified service metrics into fixed channels; resource counters become nonnegative per-second increments; gauges use levels; missing channels masked; per-series baseline median and MAD; feature channel max median absolute standardized deviation",
    "impact": "reachable non-root node with score >=3 in two consecutive 30 s late bins; onset is first bin in first pair; unknown when fewer than four measurable bins",
    "robust_scale": "max(1.4826*MAD, 0.01*abs(median), 1e-9); absolute z capped at 30",
    "depth": {"GNN0": [2,3], "GNN1": [2,3], "GNN2": [2,3,4,6], "GNN-P": [2,3,4,6]},
    "selection": "internal dev LOFO only; prefer L2 when paired 95% CI includes zero",
    "gnn0": "shared GATv2 trunk with architecture and function heads; mean cross-entropy over documented measurable labels on each head; unknown roles masked; no name or identifier embeddings",
    "changes": [
        ["Single sandbox entity kind", "Two masked role heads, L = CE_arch + CE_function", "Service architecture and function are different targets"],
        ["Sandbox GNN1 snapshot label", "Matched pre-injection input windows with subsequent injection target", "Strict pre-injection graph and feature cutoff"],
        ["Sandbox impact rule", "Reachability and sustained robust RED/resource deviation with onset bins", "Use measured RCAEval outcomes and a separate late window"],
    ],
    "max_observed_timestamp_unit": "Unix microseconds for spans; Unix seconds for metrics; Unix nanoseconds for raw logs",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def canonical(system, name):
    name = name.strip().lower()
    return ALIASES.get(system, {}).get(name, name)


def role(system, name):
    if system == "TT":
        function = TT_ROLES.get(name.removeprefix("ts-").removesuffix("-service"))
        if function and name.startswith("ts-") and name.endswith("-service"):
            return ["business-service", function, f"{TT}/{name}"]
        return None
    value = ROLES.get(system, {}).get(name)
    return [*value, OB if system == "OB" else SS] if value else None


def kind(metric):
    if "error" in metric or "drop" in metric:
        return "error"
    if any(x in metric for x in ("latency", "duration", "response-time")):
        return "duration"
    if any(x in metric for x in ("request", "workload", "throughput")):
        return "rate"
    for channel, keys in (("cpu", ("cpu",)), ("memory", ("memory", "mem")), ("disk", ("disk", "fs-", "blkio")), ("network", ("network", "socket", "bandwidth"))):
        if any(key in metric for key in keys):
            return channel
    return None


def window_score(values, times, start, stop, center, scale):
    sample = values[(times >= start) & (times < stop)]
    sample = sample[np.isfinite(sample)]
    if len(sample) < 3:
        return None
    return float(min(30, abs(np.median(sample) - center) / scale))


def metric_windows(path, system, injection):
    parquet = pq.ParquetFile(path)
    columns = parquet.schema_arrow.names
    # The second time axis in RE1-OB can differ. Do not attach those channels to the primary clock.
    boundary = next((i for i,c in enumerate(columns) if c.startswith("time__")), len(columns))
    mapping = {}
    names = set()
    for column in columns[:boundary]:
        service, sep, metric = column.partition("_")
        if sep and not service.startswith(("gke-", "worker-", "k8s-")):
            node = canonical(system, service)
            channel = kind(metric)
            if channel:
                mapping[column] = (node, channel, metric.endswith(("-total", "_total")))
    data = parquet.read(columns=["time", *mapping])
    times = data["time"].to_numpy() - injection
    early = defaultdict(dict)
    normal = defaultdict(dict)
    late = defaultdict(lambda: [None] * len(LATE))
    for column, (node, channel, counter) in mapping.items():
        values = data[column].to_numpy().astype(float)
        if np.any(np.isfinite(values) & (times < -60)):
            names.add((column.split("_",1)[0],node,"metric"))
        if counter:
            delta = np.diff(values, prepend=np.nan)
            dt = np.diff(times, prepend=np.nan)
            values = np.divide(delta, dt, out=np.full_like(delta, np.nan), where=(dt > 0) & (delta >= 0))
        ref = values[(times >= -240) & (times < -180)]
        ref = ref[np.isfinite(ref)]
        if len(ref) < 3:
            continue
        center = np.median(ref)
        scale = max(1.4826 * np.median(np.abs(ref - center)), 0.01 * abs(center), 1e-9)
        for dest, bounds in ((early, WINDOWS["early"]), (normal, WINDOWS["normal"])):
            score = window_score(values, times, *bounds, center, scale)
            if score is not None:
                dest[node][channel] = max(score, dest[node].get(channel, 0))
        for i, bounds in enumerate(LATE):
            score = window_score(values, times, *bounds, center, scale)
            if score is not None:
                prior = late[node][i]
                late[node][i] = score if prior is None else max(prior, score)
    windows = {k: times[(times >= start) & (times < stop)] for k,(start,stop) in WINDOWS.items()}
    used = {k:{"rows":len(v),"last":float(max(v)) if len(v) else None} for k,v in windows.items()}
    return names, early, normal, late, used


def edges_before(path, injection):
    if not path.exists():
        return [], set(), None
    required = {"traceID", "spanID", "parentSpanID", "serviceName", "startTime", "duration"}
    if not required.issubset(set(pl.scan_parquet(path).collect_schema().names())):
        # A trace source may legitimately contain zero spans for this case.
        # Treat it as an empty observed graph instead of failing at select().
        return [], set(), None
    cutoff = injection * 1_000_000
    spans = (pl.scan_parquet(path).select("traceID","spanID","parentSpanID","serviceName","startTime","duration")
             .with_columns((pl.col("startTime") + pl.col("duration")).alias("ended"))
             .filter((pl.col("startTime") < cutoff) & (pl.col("duration") >= 0) & (pl.col("ended") < cutoff)
                     & (pl.col("serviceName") != "") & (pl.col("traceID") != "") & (pl.col("spanID") != "")))
    nodes = spans.select("serviceName").unique().collect(engine="streaming")["serviceName"].to_list()
    parents = (spans.group_by("traceID", "spanID")
               .agg(pl.col("serviceName").first().alias("src"), pl.col("ended").max().alias("parent_end"),
                    pl.col("serviceName").n_unique().alias("n"))
               .filter(pl.col("n") == 1).drop("n").rename({"spanID": "parentSpanID"}))
    pairs = (spans.join(parents, on=["traceID","parentSpanID"])
             .filter((pl.col("src") != pl.col("serviceName")) & (pl.col("spanID") != pl.col("parentSpanID")))
             .group_by("src", "serviceName")
             .agg(pl.len().alias("count"), pl.max_horizontal("ended","parent_end").max().alias("last"))
             .collect(engine="streaming").rows())
    return pairs, set(nodes), max((r[3] for r in pairs), default=None)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def opaque(key, value):
    import hmac
    return hmac.digest(key, value.encode("utf-8"), "sha256").hex()[:24]


def run(root, output):
    check_resources(output)
    output.mkdir()
    registration = root / "lofo-registration"
    for line in (registration / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(registration / name) != expected:
            raise ValueError(f"Invalid LOFO registration: {name}")
    spec = {**SPEC, "implementation_sha256": digest(Path(__file__)),
            "scorer_sha256":digest(Path(__file__).with_name("score_rcaeval_phase1.py")),
            "lofo_sha256": digest(registration / "PREREGISTERED_LOFO.json"),
            "evidence_sha256": {name:digest(root/name) for name in ("documented-edges.csv","tt-protocol-evidence.csv")}}
    write_json(output / "SPEC.json", spec)
    (output / "SPEC.sha256").write_text(digest(output / "SPEC.json") + "\n", encoding="ascii")
    with (output / "CHANGES.md").open("w", encoding="utf-8") as f:
        f.write("# Thay đổi so với bản cũ\n\n| Cũ | Mới | Lý do |\n| --- | --- | --- |\n")
        for row in SPEC["changes"]:
            f.write("| " + " | ".join(row) + " |\n")
    key = Fernet.generate_key()
    (output / "scorer-key").write_bytes(key)
    cipher = Fernet(key)
    documented = rows(root / "documented-edges.csv")
    tt = {(x["src"], x["dst"]): x["protocol"] for x in rows(root / "tt-protocol-evidence.csv")}
    alias_rows = set()
    role_rows = set()
    counts = defaultdict(Counter)
    cases_map = {}
    graph_stats = []
    cutoff_audit = []
    position = []
    target_events = []
    observed_nodes = defaultdict(set)
    observed_edges = defaultdict(set)
    raw_nodes = defaultdict(set)
    raw_edges = defaultdict(set)
    provenance_edges = defaultdict(Counter)
    feature_paths = output / "inputs"
    feature_paths.mkdir()
    seal_paths = output / "sealed-targets"
    seal_paths.mkdir()
    for p in sorted(root.glob("parquet-*/validation.json")):
        for case in json.loads(p.read_text(encoding="utf-8"))["cases"]:
            check_resources(output)
            system, dataset, original = case["system"], case["dataset"], case["case_id"]
            injection = case["inject_time_unix_s"]
            case_id = opaque(key, original)
            cases_map[original] = case_id
            folder = p.parent / f"dataset={dataset}" / f"system={system}" / f"case_id={original}"
            metric_name = "data.parquet" if dataset == "RE1" else "metrics.parquet"
            aliases, early, normal, late, metric_audit = metric_windows(folder / metric_name, system, injection)
            pairs, span_names, edge_last = edges_before(folder / "traces.parquet", injection-60)
            aliases.update((name, canonical(system,name), "span") for name in span_names)
            log_path = folder / "logts.parquet"
            if log_path.is_file():
                aliases.update((col.rsplit("_",1)[0], canonical(system,col.rsplit("_",1)[0]), "log-template-schema")
                               for col in pq.ParquetFile(log_path).schema_arrow.names if re.search(r"_\d+$",col))
            raw_log = folder / "logs.parquet"
            if raw_log.is_file():
                log_names = (pl.scan_parquet(raw_log).filter(pl.col("timestamp") < (injection-60)*10**9)
                             .select("container_name").unique().collect(engine="streaming")["container_name"].to_list())
                aliases.update((name, canonical(system,name), "log") for name in log_names if name and name.strip())
            graph = nx.DiGraph()
            edges = Counter()
            for raw,_,modality in aliases:
                if modality != "log-template-schema":
                    raw_nodes[system].add(raw)
            for src,dst,n,last in pairs:
                u,v = canonical(system,src),canonical(system,dst)
                raw_edges[system].add((src,dst,"observed"))
                if u != v:
                    protocol = "gRPC" if system == "OB" and u in ROLES["OB"] and v in ROLES["OB"] else tt.get((u,v), "unknown")
                    edges[u,v,"observed",protocol] += n
            if system == "SS":
                edges.update({(x["src"],x["dst"],"documented",x["protocol"] or "unknown"): 1
                              for x in documented if x["system"] == system})
                for x in documented:
                    if x["system"] == system:
                        raw_edges[system].add((x["src"],x["dst"],"documented"))
                        raw_nodes[system].update((x["src"],x["dst"]))
            graph.add_nodes_from(name for _,name,modality in aliases if modality != "log-template-schema")
            graph.add_edges_from((u,v) for u,v,_,_ in edges)
            node_ids = {name:opaque(key, f"{case_id}:{name}") for name in graph.nodes}
            alias_rows.update((system,*x,"release identifiers" if x[0]==x[1] else "cross-modality alias") for x in aliases)
            roles = {}
            for name, token in node_ids.items():
                value = role(system,name)
                if value:
                    roles[token] = {"architecture":value[0],"function":value[1],"source_url":value[2],"label_source":"documented-architecture"}
                    role_rows.add((system,name,*value,"documented-architecture"))
            root_name = canonical(system,case["root_service"])
            distances = nx.single_source_shortest_path_length(graph,root_name) if root_name in graph else {}
            impact = {}
            for name,dist in distances.items():
                values = late.get(name, [None]*len(LATE))
                if dist == 0 or any(value is None for value in values):
                    continue
                onset = next((LATE[i][0] for i in range(len(values)-1) if min(values[i:i+2]) >= 3), None)
                impact[node_ids[name]] = {"affected":onset is not None,"onset_seconds":onset,"hops":dist,
                                          "label_source":"measured-from-metrics"}
                if onset is not None:
                    target_events.append((system,dist))
            onset_order = {onset:i+1 for i,onset in enumerate(sorted(
                {x["onset_seconds"] for x in impact.values() if x["onset_seconds"] is not None}
            ))}
            for label in impact.values():
                label["onset_order"] = onset_order.get(label["onset_seconds"])
            valid_gnn1 = bool(early and normal) and any(all(s is not None for s in v[:2]) for v in late.values())
            if valid_gnn1:
                series = case["tables"]["data.csv" if dataset=="RE1" else "metrics.csv"]
                capture_start = series["first"]
                position.append((system, injection-90-capture_start, injection-30-capture_start))
            violations = sum(x["rows"] for k,x in metric_audit.items()
                             if x["last"] is not None and x["last"] >= WINDOWS[k][1])
            violations += int(edge_last is not None and edge_last >= (injection-60)*1_000_000)
            if violations:
                raise ValueError(f"Cutoff violation in {original}")
            cutoff_audit.append((case_id,system,dataset,metric_audit["reference"]["rows"],
                                 metric_audit["normal"]["rows"],metric_audit["early"]["rows"],
                                 metric_audit["early"]["last"],
                                 (edge_last-injection*1_000_000) if edge_last is not None else None,violations))
            def features(values, name):
                return [values.get(name,{}).get(channel) for channel in CHANNELS]
            payload = {"case":case_id,"nodes":[{"id":token,"early":features(early,name),
                                                  "normal":features(normal,name)} for name,token in sorted(node_ids.items(),key=lambda x:x[1])],
                       "edges": sorted((node_ids[u],node_ids[v],source,protocol,n) for (u,v,source,protocol),n in edges.items())}
            write_json(feature_paths / f"{case_id}.json",payload)
            targets = {"case":case_id,"gnn0":roles,"gnn1":[0,1] if valid_gnn1 else [],"gnn2":node_ids.get(root_name),
                       "gnn_p":impact}
            (seal_paths / f"{case_id}.bin").write_bytes(cipher.encrypt(json.dumps(targets,sort_keys=True).encode()))
            diameter = max((max(v.values(),default=0) for _,v in nx.all_pairs_shortest_path_length(graph)),default=0)
            graph_stats.append((case_id,system,dataset,len(graph),len(edges),diameter,len(impact),sum(x["affected"] for x in impact.values())))
            counts[system].update(cases=1,nodes=len(graph),edges=len(edges),gnn0_labels=len(roles),gnn1_pairs=int(valid_gnn1),gnn2_roots=int(root_name in graph),impact_labels=len(impact),affected=sum(x["affected"] for x in impact.values()))
            counts[system].update(source for _,_,source,_ in edges)
            observed_nodes[system].update(graph.nodes)
            observed_edges[system].update(edges)
            provenance_edges[system].update(edges)
        print(p.parent.name, "prepared", flush=True)
    def csv_out(name, columns, values):
        with (output/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(columns)
            writer.writerows(values)
    csv_out("ALIASES.csv",["system","raw","canonical","modality","basis"], sorted(alias_rows))
    csv_out("ROLES.csv",["system","canonical","architecture","function","source_url","label_source"],sorted(role_rows))
    csv_out("GRAPH_STATS.csv",["case","system","dataset","nodes","edges","directed_finite_diameter","impact_labels","affected"],graph_stats)
    csv_out("CUTOFF_EDGES.csv",["system","src","dst","edge_source","protocol","support"],
            sorted((system,*edge,count) for system,edges in provenance_edges.items() for edge,count in edges.items()))
    csv_out("CUTOFF_AUDIT.csv",["case","system","dataset","reference_rows","normal_rows","early_rows",
            "last_feature_seconds_from_injection","last_edge_microseconds_from_injection","violations"],cutoff_audit)
    mapped = [(x["axis"],x["held_family"],cases_map[x["case_id"]],x["partition"]) for x in rows(registration / "SPLITS.csv")]
    csv_out("FOLDS.csv",["axis","family","case","partition"],mapped)
    result = {}
    for system, count in counts.items():
        subset = [(a,b) for s,a,b in position if s==system]
        neg = np.asarray([a for a,_ in subset])
        pos = np.asarray([b for _,b in subset])
        auc = float(((pos[:,None]>neg).mean()+0.5*(pos[:,None]==neg).mean())) if len(pos) else None
        result[system]={**count,"raw_unique_nodes":len(raw_nodes[system]),"raw_unique_edges":len(raw_edges[system]),
                        "unique_nodes":len(observed_nodes[system]),"unique_edges":len(observed_edges[system]),
                        "position_only_auc":auc,"diameters":dict(Counter(r[5] for r in graph_stats if r[1]==system)),
                        "affected_hops":dict(Counter(h for s,h in target_events if s==system))}
    write_json(output/"SUMMARY.json", {"systems":result,"post_cutoff_feature_rows":sum(x[-1] for x in cutoff_audit),
                "cutoff_checks":"metric windows exclude each upper boundary; both span completions precede the shared graph cutoff at injection minus 60 seconds; log values are excluded from model features"})
    freeze = {path.relative_to(output).as_posix():digest(path) for path in [output/"SPEC.json",output/"FOLDS.csv",*feature_paths.glob("*.json"),*seal_paths.glob("*.bin")]}
    write_json(output/"SEAL.json",freeze)
    (output/"SEAL.sha256").write_text(digest(output/"SEAL.json")+"\n",encoding="ascii")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.source,args.output)
