"""Collect the preregistered V5 workload on a dedicated single-node cluster."""

import json
from datetime import time as at
import random
import subprocess
import time
from pathlib import Path

import collect_t2_v2 as c
import resume_t2_v4 as runtime

CLUSTER = "logrca-phase4x-v5"
TAG = "logrca-phase4x-v5:py312"
TOOLS = c.ROOT / "results/logrca-phase4x-v5-tools"
DATA = c.ROOT / "results/logrca-phase4x-v5"
OUT = c.OUT / "v5"
POLICY = c.REBUILD / "preregistered-v5.json"
IMAGE = "python@" + c.PYTHON_IMAGE
FAMILIES = {
    "quorum-noisy-missing": {
        "down-0": ["up-0"], "down-1": ["up-1"],
        "down-2": ["up-2"], "down-3": ["up-2", "up-1"]},
    "decoy-transient-witness": {
        "down-0": ["up-0"], "down-1": ["up-1"], "down-2": ["up-2"],
        "down-3": ["up-0", "up-1", "up-2"]},
    "multihop-quorum": {
        "mid-0": ["up-0"], "mid-1": ["up-1"], "mid-2": ["up-2"],
        "down-0": ["mid-0"], "down-1": ["mid-1"],
        "down-2": ["mid-2"], "down-3": ["mid-0", "mid-2"]},
}


def specify():
    choices = sorted(FAMILIES)
    random.Random(1505).shuffle(choices)
    proposal = {
        "written_at": c.now().isoformat(), "reason": "V4 dev saturated simple rules; no sealed labels inspected",
        "collector_sha256": c.sha(Path(__file__).read_bytes()),
        "base_collector_sha256": c.sha(Path(c.__file__).read_bytes()),
        "seed": 1505, "families": FAMILIES, "split": {"dev": choices[:2], "sealed": choices[2:]},
        "target_per_family": 30, "balanced_root": "10 per candidate, seeded order",
        "collection_vn": ["11:40", "12:45"], "freeze_vn": "14:30",
        "resource_floor_bytes": {"ram": 3_000_000_000, "disk": 6_000_000_000},
        "fault": "one injected primary root, negative pre-inject and positive post-inject phase",
        "impact": "same v4 rule: both probes after cutoff are degraded, uncorrupted probes",
        "telemetry": {
            "all": "preserve raw observations for lineage, restrict benchmark inputs to observed_*",
            "quorum-noisy-missing": "mask each available binary probe with p=.25; otherwise flip with p=.15",
            "decoy-transient-witness": "random different backend briefly rejects requests only before cutoff; root sustained",
            "multihop-quorum": "two-hop dependency path; downstream node 3 tolerates one degraded input",
        },
        "evaluation": "Separate pilot. Never pool with v4. New holdout remains sealed until an eligible model and scoring plan are locked.",
    }
    with POLICY.open("xb") as stream:
        stream.write((json.dumps(proposal, sort_keys=True, indent=2) + "\n").encode())
    (POLICY.parent/"PREREGISTERED_V5_SHA256.txt").write_text(f"{c.sha(POLICY.read_bytes())}  {POLICY.name}\n")


def guard():
    ram, disk = runtime.raw_resources()
    if c.now().time() >= at(12, 45) or ram < 3_000_000_000 or disk < 6_000_000_000:
        raise RuntimeError(f"V5 acquisition stopped: {c.now()}, RAM={ram}, disk={disk}")


def setup(namespace, family):
    c.kube("create", "namespace", namespace)
    architecture = FAMILIES[family]
    ips, uids, edges = {}, {}, []
    for names in (c.BACKENDS, [n for n in architecture if n.startswith("mid")], c.CLIENTS):
        if not names:
            continue
        items = []
        for name in names:
            upstream = architecture.get(name, [])
            spec = c.pod(name, [ips[n] for n in upstream])
            if len(upstream) > 1 and family != "decoy-transient-witness":
                container = spec["spec"]["containers"][0]
                container["command"][-1] = c.SERVER.replace("if all(states) else", "if any(states) else")
            items.append(spec)
        c.kube("-n", namespace, "create", "-f", "-", data=json.dumps({"apiVersion":"v1","kind":"List","items":items}))
        c.kube("-n", namespace, "wait", "--for=condition=Ready", "pod", "--all", "--timeout=55s", timeout=60)
        for pod in json.loads(c.kube("-n", namespace, "get", "pods", "-o", "json"))["items"]:
            name = pod["metadata"]["name"]
            ips[name], uids[name] = pod["status"]["podIP"], pod["metadata"]["uid"]
            dep = pod["spec"]["containers"][0]["env"][0].get("value", "")
            if name in names and dep:
                for addr in dep.split(","):
                    by_ip = {address: node for node, address in ips.items()}
                    edges.append({"source":uids[by_ip[addr]],"target":uids[name],"evidence":"observed Pod spec DEPENDS"})
    return ips, uids, edges, time.time()


def incident(namespace, family, index, root, fixture):
    ips, uids, edges, edge_time = fixture
    channels = c.BACKENDS + c.CLIENTS
    rng = random.Random(f"1505:{family}:{index}")
    decoy = rng.choice([n for n in c.BACKENDS if n != root]) if family == "decoy-transient-witness" else None

    def probe(names, schedule):
        waves = c.execute(namespace, "down-0", c.PROBE, json.dumps([ips[n] for n in names]), json.dumps(schedule))
        back = {ips[n]: uids[n] for n in names}
        for wave in waves:
            wave["nodes"] = {back[address]: item for address, item in wave["nodes"].items()}
        return waves

    baseline = probe(channels, [0])
    if any(v["degraded"] for v in baseline[0]["nodes"].values()):
        raise ValueError("Unstable baseline")
    if json.loads(c.kube("-n",namespace,"get","pod",root,"-o","json"))["metadata"]["uid"] != uids[root]:
        raise ValueError("Injector UID changed")
    try:
        ack = c.execute(namespace, root, c.CONTROL, "upstream-explicit-rejection")
        decoy_ack = c.execute(namespace, decoy, c.CONTROL, "reply-corruption") if decoy else None
        symptoms = probe(channels, [0])
        decoy_reset = c.execute(namespace, decoy, c.CONTROL, "normal") if decoy else None
        cutoff = time.time()+.2
        post = probe(c.CLIENTS, [cutoff+.5, cutoff+1.5])
        if not edge_time <= ack["acknowledged_at"] <= min(v["observed_at"] for v in symptoms[0]["nodes"].values()):
            raise ValueError("Invalid graph/injector chronology")
        if max(v["available_at"] for v in symptoms[0]["nodes"].values()) > cutoff or any(
            v["observed_at"] <= cutoff for wave in post for v in wave["nodes"].values()
        ):
            raise ValueError("Cutoff violation")
    finally:
        c.execute(namespace, root, c.CONTROL, "normal")
        if decoy:
            c.execute(namespace, decoy, c.CONTROL, "normal")
    observed = []
    for wave in baseline+symptoms:
        view = {}
        for node in channels:
            uid = uids[node]
            if node in c.BACKENDS and family != "decoy-transient-witness":
                continue
            raw = wave["nodes"][uid]["degraded"]
            if family == "quorum-noisy-missing":
                if rng.random() < .25:
                    continue
                raw ^= int(rng.random() < .15)
            view[uid] = raw
        observed.append(view)
    impact = {uid:int(all(w["nodes"][uid]["degraded"] for w in post)) for uid in (uids[n] for n in c.CLIENTS)}
    return {"root_uid":uids[root],"root_label_source":"generator-truth","injection_ack":ack,
            "decoy_uid":uids[decoy] if decoy else None,"decoy_ack":decoy_ack,"decoy_reset":decoy_reset,
            "fault_labels":[0,1],"candidates":[uids[n] for n in c.BACKENDS],"node_uids":uids,
            "downstream":[uids[n] for n in c.CLIENTS],"dependency_edges":edges,
            "edges_available_at":edge_time,"prediction_cutoff":cutoff,"baseline":baseline,"symptoms":symptoms,
            "observed_baseline":observed[0],"observed_symptoms":observed[1],"post_cutoff":post,"impact_by_uid":impact,
            "impact_label_source":"rule-derived","graph_provenance":"tier-A"}


def main():
    digest = c.sha(POLICY.read_bytes())
    p = json.loads(POLICY.read_bytes())
    if digest != (POLICY.parent/"PREREGISTERED_V5_SHA256.txt").read_text().split()[0]:
        raise ValueError("V5 preregistration mismatch")
    source_hash = c.sha(Path(__file__).read_bytes())
    if p["collector_sha256"] != source_hash:
        amendment = POLICY.parent/"preregistered-v5-collector-amendment.json"
        patched = json.loads(amendment.read_bytes())
        if (patched["policy_sha256"], patched["collector_sha256"]) != (digest, source_hash) or (
            c.sha(amendment.read_bytes()) != amendment.with_suffix(".sha256").read_text().split()[0]
        ):
            raise ValueError("Unregistered V5 collector change")
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    if any(DATA.glob("*/*.json")) or (OUT/"ledger.jsonl").exists():
        raise ValueError("Refusing to overwrite V5 collection")
    TOOLS.mkdir(exist_ok=True)
    exe = runtime.execute
    kind = str(runtime.KIND)
    config = str(TOOLS/"kubeconfig")
    active = CLUSTER + "-control-plane"
    c.TOOLS, c.CONTEXT, c.IMAGE = TOOLS, "kind-"+CLUSTER, TAG
    if exe("docker","inspect",active,check=False).returncode == 0:
        raise ValueError("Cluster name already in use")
    owned_volumes = set(exe("docker","volume","ls","-q").stdout.splitlines())
    counts = {family:0 for family in FAMILIES}
    created_tag = False
    try:
        guard()
        exe(kind,"create","cluster","--name",CLUSTER,"--image",c.NODE_IMAGE,"--kubeconfig",config,"--wait","155s",timeout=185)
        exe("docker","image","tag",IMAGE,TAG)
        created_tag = True
        exe(kind,"load","docker-image",TAG,"--name",CLUSTER,timeout=90)
        node = json.loads(c.kube("get","node",active,"-o","json"))
        manifest = OUT/"cluster_manifest.json"
        c.write_json(manifest, {"cluster":CLUSTER,"node":node["metadata"],"node_image":c.NODE_IMAGE,"fixture_image":IMAGE,
                               "kubectl":json.loads(c.kube("version","-o","json")),"kind":exe(kind,"version").stdout.strip(),
                               "policy_sha256":digest,"collector_sha256":source_hash})
        mh = c.sha(manifest.read_bytes())
        manifest.with_suffix(".sha256").write_text(f"{mh}  {manifest.name}\n")
        while c.now().time() < at(11,40):
            guard()
            time.sleep(5)
        checkpoint = time.monotonic()
        for split, groups in p["split"].items():
            (DATA/split).mkdir(exist_ok=True)
            for family in groups:
                guard()
                fixture = setup(family, family)
                roots = c.BACKENDS*10
                random.Random(f"1505:{family}").shuffle(roots)
                for index, root in enumerate(roots):
                    for attempt in range(3):
                        guard()
                        try:
                            row = incident(family, family, index, root, fixture)
                            break
                        except (ValueError, subprocess.SubprocessError):
                            if attempt == 2:
                                raise
                    guard()
                    key = f"{family}-{index:03d}"
                    row.update(incident_id=key,family=family,split=split,policy_sha256=digest,manifest_sha256=mh)
                    dest = DATA/split/(key+".json")
                    c.write_json(dest,row)
                    hashed = c.sha(dest.read_bytes())
                    dest.with_suffix(".sha256").write_text(f"{hashed}  {dest.name}\n")
                    counts[family] += 1
                    with (OUT/"ledger.jsonl").open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps({"id":key,"family":family,"split":split,"sha256":hashed,
                                                 "collected_at":c.now().isoformat()})+"\n")
                    if time.monotonic() - checkpoint >= 1200:
                        save_progress(exe)
                        checkpoint = time.monotonic()
                c.kube("delete","ns",family,"--timeout=50s",timeout=55)
    finally:
        try:
            info = exe("docker","inspect",active,check=False)
            volumes = set()
            if info.returncode == 0:
                obj = json.loads(info.stdout)[0]
                if obj["Config"]["Labels"].get("io.x-k8s.kind.cluster") != CLUSTER:
                    raise ValueError("Cannot prove cluster ownership")
                volumes = {item["Name"] for item in obj["Mounts"] if item["Type"] == "volume"} - owned_volumes
                exe(kind,"delete","cluster","--name",CLUSTER,"--kubeconfig",config)
            for volume in volumes:
                exe("docker","volume","rm",volume,check=False)
        finally:
            if created_tag:
                exe("docker","image","rm",TAG,check=False)
            exe("docker","image","rm",IMAGE,check=False)
            c.write_json(OUT/"summary.json", {"at":c.now().isoformat(),"counts":counts,"eligible":all(v==30 for v in counts.values()),
                                              "cluster_absent":exe("docker","inspect",active,check=False).returncode!=0})
            save_progress(exe)


def save_progress(exe):
    exe("git","add","--",str(OUT))
    for split, path in (("dev",DATA/"dev"), ("sealed",DATA/"sealed"/"*.sha256")):
        if (DATA/split).is_dir():
            exe("git","add","-f","--",str(path),check=False)
    exe("git","commit","--quiet","-m","Checkpoint phase 4X v5 collection","--",
        str(OUT),*[str(path) for path in (DATA/"dev", DATA/"sealed"/"*.sha256")
                   if (path if path.suffix == "" else path.parent).is_dir()],check=False)


if __name__ == "__main__":
    import sys
    specify() if sys.argv[1:] == ["--specify"] else main()
