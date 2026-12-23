"""Acquire isolated, cutoff-scoped T2-V2 graphs on a dedicated one-node kind cluster."""

import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, time as at, timedelta, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
REBUILD = ROOT / "runs/rebuild"
OUT = REBUILD / "phase4x"
DATA = ROOT / "results/logrca-t2-v2"
TOOLS = ROOT / "results/logrca-t2-v2-tools"
CONTEXT = "kind-logrca-t2-v2"
IMAGE = "logrca-t2-v2-fixture:py312"
VN = timezone(timedelta(hours=7))
BACKENDS = [f"up-{i}" for i in range(3)]
CLIENTS = [f"down-{i}" for i in range(4)]
PYTHON_IMAGE = "sha256:a61cbd76a882645de7f91423329fe43a67eed60d7da24f9e5331414bb3618b20"
NODE_IMAGE = "kindest/node:v1.32.2@sha256:f226345927d7e348497136874b6d207e0b32cc52154ad8323129352923a3142f"
SERVER = r"""
import json,os,socket,socketserver,time
from pathlib import Path
def healthy(host):
    try:
        with socket.create_connection((host,8080),timeout=.19) as s:
            s.settimeout(.19)
            return s.makefile('rb').readline()==b'VALID\n'
    except OSError:return False
class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        if os.environ.get('DEPENDS'):
            states=[healthy(host) for host in os.environ['DEPENDS'].split(',')]
            self.request.sendall(b'VALID\n' if all(states) else b'IMPACT\n')
            return
        path=Path('/tmp/t2-mode')
        mode=path.read_text() if path.exists() else 'normal'
        if mode=='upstream-response-delay':
            time.sleep(.6)
            response=b'VALID\n'
        elif mode=='upstream-request-drop':
            time.sleep(.6)
            return
        else:
            response={'reply-corruption':b'XYZ\n','reply-truncation':b'VAL',
                      'upstream-empty-response':b'','upstream-explicit-rejection':b'ERROR\n'}.get(mode,b'VALID\n')
        try:self.request.sendall(response)
        except OSError:pass
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
with Server(('0.0.0.0',8080),Handler) as server:
    server.serve_forever()
"""
CONTROL = r"""
import json,os,sys,time
with open('/tmp/t2-next','w') as f: f.write(sys.argv[1])
os.replace('/tmp/t2-next','/tmp/t2-mode')
assert open('/tmp/t2-mode').read()==sys.argv[1]
print(json.dumps({'mode':sys.argv[1],'acknowledged_at':time.time()}))
"""
PROBE = r"""
import concurrent.futures,json,socket,sys,time
hosts=json.loads(sys.argv[1])
schedule=json.loads(sys.argv[2])
def check(host):
    now=time.time()
    try:
        with socket.create_connection((host,8080),timeout=.58) as s:
            s.settimeout(.58)
            good=s.makefile('rb').readline()==b'VALID\n'
    except OSError:good=False
    return {'observed_at':now,'available_at':time.time(),'degraded':int(not good)}
rows=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for stamp in schedule:
        time.sleep(max(0,stamp-time.time()))
        values=dict(zip(hosts,pool.map(check,hosts)))
        rows.append({'scheduled_at':stamp,'nodes':values})
print(json.dumps(rows))
"""


def now():
    return datetime.now(VN)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def subprocess_run(*args, data=None, timeout=30):
    return subprocess.run(args, cwd=ROOT, input=data, capture_output=True, text=True,
                          timeout=timeout, check=True).stdout.strip()


def kube(*args, data=None, timeout=26):
    return subprocess_run("kubectl", "--kubeconfig", str(TOOLS/"kubeconfig"), "--context",
                          CONTEXT, "--request-timeout=20s", *args, data=data, timeout=timeout)


def resources():
    ram, disk = psutil.virtual_memory().available, shutil.disk_usage(ROOT).free
    if ram < 3_000_000_000 or disk < 6_000_000_000:
        raise RuntimeError(f"RESOURCE_STOP: RAM={ram}, disk={disk}")
    if now().time() >= at(12,30):
        raise RuntimeError("TIME_STOP: 12:30 reached")
    return ram, disk


def pod(name, dependencies):
    return {"apiVersion":"v1","kind":"Pod","metadata":{"name":name},
            "spec":{"containers":[{"name":"fixture","image":IMAGE,"imagePullPolicy":"Never",
                    "command":["python","-c",SERVER],"env":[{"name":"DEPENDS","value":",".join(dependencies)}],
                    "readinessProbe":{"tcpSocket":{"port":8080},"periodSeconds":1},
                    "resources":{"requests":{"memory":"16Mi","cpu":"5m"},
                                 "limits":{"memory":"52Mi","cpu":"150m"}}}]}}


def cluster_manifest():
    entries = json.loads(kube("get","nodes","-o","json"))["items"]
    if len(entries)!=1 or entries[0]["metadata"]["name"]!="logrca-t2-v2-control-plane":
        raise ValueError("Expected dedicated named single-node cluster")
    n=entries[0]
    if not any(x["type"]=="Ready" and x["status"]=="True" for x in n["status"]["conditions"]):
        raise ValueError("Cluster node is not Ready")
    k=ROOT/"results/logrca-t2-tools/kind.exe"
    return {"cluster":CONTEXT,"kind":subprocess_run(str(k),"version"),"kubectl":json.loads(kube("version","-o","json")),
            "created_at":n["metadata"]["creationTimestamp"],"node_uid":n["metadata"]["uid"],
            "node_image":NODE_IMAGE,"fixture_image_digest":PYTHON_IMAGE,"graph_provenance":"tier-A",
            "collector_sha256":sha(Path(__file__).read_bytes())}


def setup(ns, family):
    kube("create","namespace",ns)
    kube("-n",ns,"create","-f","-",data=json.dumps({"apiVersion":"v1","kind":"List",
         "items":[pod(n,[]) for n in BACKENDS]}))
    kube("-n",ns,"wait","--for=condition=Ready","pod","--all","--timeout=55s",timeout=60)
    observed=json.loads(kube("-n",ns,"get","pods","-o","json"))["items"]
    ips={x["metadata"]["name"]:x["status"]["podIP"] for x in observed}
    phase=int(sha(family.encode())[:8],16)%3
    b=[BACKENDS[(i+phase)%3] for i in range(3)]
    declarations={CLIENTS[0]:[b[0]],CLIENTS[1]:[b[1]],CLIENTS[2]:[b[2]],CLIENTS[3]:[b[0],b[1]]}
    kube("-n",ns,"create","-f","-",data=json.dumps({"apiVersion":"v1","kind":"List",
         "items":[pod(n,[ips[v] for v in deps]) for n,deps in declarations.items()]}))
    kube("-n",ns,"wait","--for=condition=Ready","pod","--all","--timeout=55s",timeout=60)
    pods=json.loads(kube("-n",ns,"get","pods","-o","json"))["items"]
    by_name={p["metadata"]["name"]:p for p in pods}
    by_ip={p["status"]["podIP"]:p for p in pods}
    ids={name:p["metadata"]["uid"] for name,p in by_name.items()}
    edges=[]
    for client in CLIENTS:
        env=by_name[client]["spec"]["containers"][0]["env"]
        value=next(x["value"] for x in env if x["name"]=="DEPENDS")
        for address in value.split(","):
            upstream=by_ip[address]
            assert upstream["metadata"]["name"] in BACKENDS
            edges.append({"source":upstream["metadata"]["uid"],"target":ids[client],
                          "evidence":"spec.containers[0].env[DEPENDS] bound to observed Pod IP"})
    return ids,{name:p["status"]["podIP"] for name,p in by_name.items()},edges,time.time()


def execute(ns, name, code, *args):
    return json.loads(kube("-n",ns,"exec",name,"--","python","-c",code,*args))


def capture(ns,family,split,index,target,fixture,policy_hash,manifest_hash):
    ids,ips,edges,available=fixture
    addresses=json.dumps([ips[n] for n in CLIENTS])
    base=execute(ns,CLIENTS[0],PROBE,addresses,json.dumps([0,0,0]))
    if len(base)!=3 or any(obs["degraded"] for t in base for obs in t["nodes"].values()):
        raise ValueError("Unstable baseline")
    status=json.loads(kube("-n",ns,"get","pod",target,"-o","json"))
    if status["metadata"]["uid"]!=ids[target]:
        raise ValueError("Injector target UID changed")
    try:
        ack=execute(ns,target,CONTROL,family)
        symptoms=execute(ns,CLIENTS[0],PROBE,addresses,json.dumps([0]))
        cutoff=time.time()+.48
        post=execute(ns,CLIENTS[0],PROBE,addresses,json.dumps([cutoff+.5,cutoff+1.5]))
        if not available <= ack["acknowledged_at"] <= min(x["observed_at"] for x in symptoms[0]["nodes"].values()):
            raise ValueError("Injection chronology failed")
        if max(x["available_at"] for x in symptoms[0]["nodes"].values())>cutoff:
            raise ValueError("Symptoms unavailable at prediction cutoff")
        for wave, expected in zip(post,(cutoff+.5,cutoff+1.5),strict=True):
            if any(not expected-.025 <= x["observed_at"] <= expected+.30 for x in wave["nodes"].values()):
                raise ValueError("Post-cutoff timing tolerance exceeded")
    finally:
        execute(ns,target,CONTROL,"normal")
    uid_address={ips[n]:ids[n] for n in CLIENTS}
    marks={uid:int(all(w["nodes"][addr]["degraded"] for w in post))
           for addr,uid in uid_address.items()}
    if len(marks)!=4 or set(marks.values())!={0,1}:
        raise ValueError("Expected both affected and unaffected downstream nodes")
    key=f"t2v2-{family}-{index:03}"
    for wave in base+symptoms+post:
        wave["nodes"]={uid_address[address]:obs for address,obs in wave["nodes"].items()}
    row={"incident_id":key,"family":family,"split":split,"namespace":ns,"graph_provenance":"tier-A",
         "root_uid":ids[target],"root_label_source":"generator-truth","candidates":[ids[n] for n in BACKENDS],
         "downstream":[ids[n] for n in CLIENTS],"dependency_edges":edges,"edges_available_at":available,
         "injection_ack":ack,"prediction_cutoff":cutoff,"baseline":base,"symptoms":symptoms,"post_cutoff":post,
         "impact_by_uid":marks,"impact_label_source":"rule-derived","policy_sha256":policy_hash,
         "cluster_manifest_sha256":manifest_hash}
    path=DATA/split/(key+".json")
    blob=(json.dumps(row,sort_keys=True)+"\n").encode()
    with path.open("xb") as stream:
        stream.write(blob); stream.flush(); os.fsync(stream.fileno())
    digest=sha(blob)
    path.with_suffix(".sha256").write_bytes(f"{digest}  {path.name}\n".encode())
    # Publish root balancing and eligibility counts without logging sealed payloads.
    ledger={"id":key,"family":family,"split":split,"sha256":digest,
            "root_verified":True,"impact_nodes":len(marks),"at":now().isoformat()}
    with (OUT/"T2_V2_LEDGER.jsonl").open("a",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(ledger)+"\n")
    print(f"{key} {split} {digest}",flush=True)


def main():
    p=REBUILD/"preregistered-v4.json"
    raw=p.read_bytes()
    policy_hash=sha(raw)
    if policy_hash!=(REBUILD/"PREREGISTERED_V4_SHA256.txt").read_text().split()[0]:
        raise ValueError("V4 preregistration hash changed")
    if DATA.exists():
        raise FileExistsError(DATA)
    resources()
    policy=json.loads(raw)
    for split in ("dev","sealed"):
        (DATA/split).mkdir(parents=True)
    manifest=OUT/"T2_V2_CLUSTER_MANIFEST.json"
    write_json(manifest,cluster_manifest())
    manifest_hash=sha(manifest.read_bytes())
    manifest.with_suffix(".sha256").write_bytes(f"{manifest_hash}  {manifest.name}\n".encode())
    summary=Counter()
    tick=time.monotonic()-601
    for fidx,family in enumerate(policy["design"]["families"]):
        ns=f"logrca-t2-v2-f{fidx}"
        split="dev" if family in policy["family_split"]["development"] else "sealed"
        order=BACKENDS*12
        random.Random(f"1305:{family}").shuffle(order)
        try:
            fixture=setup(ns,family)
            for i,target in enumerate(order):
                ram,disk=resources()
                if time.monotonic()-tick>=600:
                    tick=time.monotonic()
                    with (OUT/"T2_V2_RESOURCES.jsonl").open("a",encoding="utf-8",newline="\n") as f:
                        f.write(json.dumps({"at":now().isoformat(),"ram":ram,"disk":disk})+"\n")
                for attempt in range(3):
                    try:
                        capture(ns,family,split,i,target,fixture,policy_hash,manifest_hash)
                        summary[family]+=1
                        break
                    except (ValueError,subprocess.SubprocessError) as error:
                        with (OUT/"T2_V2_FAILURES.jsonl").open("a",encoding="utf-8",newline="\n") as f:
                            f.write(json.dumps({"family":family,"index":i,"attempt":attempt+1,"error":str(error),
                                                "at":now().isoformat()})+"\n")
        finally:
            kube("delete","ns",ns,"--ignore-not-found","--wait=true","--timeout=55s",timeout=65)
    write_json(OUT/"T2_V2_ACQUISITION.json",{"completed_at":now().isoformat(),"eligible":sum(summary.values()),
         "families":dict(summary),"policy_sha256":policy_hash})

if __name__=="__main__":
    main()
