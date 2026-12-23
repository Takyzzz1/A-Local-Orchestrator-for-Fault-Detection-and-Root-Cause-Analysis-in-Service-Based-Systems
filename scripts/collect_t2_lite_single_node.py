"""Single-node, isolated T2-LITE acquisition; uses only the explicit kubeconfig."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"runs/rebuild"
OUT=RUN/"phase4x"
TOOLS=ROOT/"results/logrca-t2-tools"
DATA=ROOT/"results/logrca-t2-primary"
CTX="kind-logrca-t2"
NS="logrca-t2-collection"
IMAGE="logrca-t2-fixture:py312"
VN=timezone(timedelta(hours=7))
FAMILIES=("container-process-stop","listener-bind-mismatch","loopback-bind-only",
          "connection-backlog-pressure","backend-accept-delay")
SERVER=r"""
import json,os,select,socket,time
def state():
    try:
        return open('/tmp/mode').read().strip()
    except FileNotFoundError:
        return 'normal'
open('/tmp/server.pid','w').write(str(os.getpid()))
mode=None
while True:
    new=state()
    if new!=mode:
        if mode is not None: sock.close()
        sock=socket.socket()
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('127.0.0.1' if new=='loopback-bind-only' else '0.0.0.0',
                   8081 if new=='listener-bind-mismatch' else 8080))
        sock.listen(1 if new=='connection-backlog-pressure' else 32)
        mode=new
        open('/tmp/applied','w').write(mode)
    if mode=='connection-backlog-pressure':
        time.sleep(.025)
        continue
    if mode=='backend-accept-delay':
        time.sleep(.025)
        continue
    if select.select([sock],[],[],.025)[0]:
        c,_=sock.accept()
        try: c.sendall(b'OK')
        except OSError: pass
        c.close()
"""
INJECT=r"""
import json,os,signal,socket,sys,time
mode=sys.argv[1]
pid=int(open('/tmp/server.pid').read())
if mode=='container-process-stop':
    os.kill(pid,signal.SIGSTOP)
elif mode=='restore-process':
    os.kill(pid,signal.SIGCONT)
else:
    with open('/tmp/pending','w') as f: f.write(mode)
    os.replace('/tmp/pending','/tmp/mode')
    until=time.monotonic()+2
    while time.monotonic()<until:
        if open('/tmp/applied').read()==mode: break
        time.sleep(.025)
    else: raise RuntimeError('Server did not acknowledge the requested mode')
    if mode=='connection-backlog-pressure':
        sockets=[]
        for _ in range(3):
            try: sockets.append(socket.create_connection(('127.0.0.1',8080),timeout=.15))
            except OSError: pass
        if len(sockets)<2: raise RuntimeError('Backlog could not be prefilled')
        print(json.dumps({'mode':mode,'pid':pid,'accepted_at':time.time(),'backlog_connections':len(sockets)}),flush=True)
        time.sleep(4.0)
        raise SystemExit
print(json.dumps({'mode':mode,'pid':pid,'accepted_at':time.time()}))
"""
PROBE=r"""
import json,socket,sys,time
rows=[]
for _ in range(int(sys.argv[1])):
    t=time.time()
    try:
        with socket.create_connection(('backend',8080),timeout=.45) as s:
            s.settimeout(.45)
            ok=s.recv(2)==b'OK'
    except OSError:
        ok=False
    rows.append(dict(observed_at=t,available_at=time.time(),degraded=int(not ok)))
    time.sleep(.04)
print(json.dumps(rows))
"""


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def command(*args, data=None, timeout=20):
    return subprocess.run(["kubectl","--kubeconfig",str(TOOLS/"kubeconfig"),"--context",CTX,
                           "--request-timeout=12s",*args],input=data,text=True,
                          capture_output=True,check=True,timeout=timeout).stdout


def kube(*args, **kwargs):
    return command("-n",NS,*args,**kwargs)


def execute(pod, code, *args):
    return json.loads(kube("exec",pod,"--","python","-c",code,*args))


def resource_check():
    memory=psutil.virtual_memory().available
    disk=shutil.disk_usage(ROOT).free
    now=datetime.now(VN)
    if memory<3_000_000_000 or disk<6_000_000_000:
        raise RuntimeError(f"Resource floor failed: RAM={memory}, disk={disk}")
    if (now.hour,now.minute)>=(12,0):
        raise RuntimeError("Noon collection stop")
    return memory,disk


def pod(name,args):
    return {"apiVersion":"v1","kind":"Pod","metadata":{"name":name,"labels":{"t2lite":name}},
            "spec":{"containers":[{"name":"workload","image":IMAGE,"imagePullPolicy":"Never",
                                   "command":["python","-c",args],
                                   "resources":{"requests":{"memory":"24Mi","cpu":"10m"},
                                                "limits":{"memory":"80Mi","cpu":"250m"}}}]}}


def initialize():
    nodes=json.loads(command("get","nodes","-o","json"))["items"]
    if len(nodes)!=1 or nodes[0]["metadata"]["name"]!="logrca-t2-control-plane":
        raise RuntimeError("Expected the dedicated one-node logrca-t2 cluster")
    command("create","namespace",NS)
    manifest={"apiVersion":"v1","kind":"List","items":[pod("backend",SERVER),
            pod("client","import time;time.sleep(15000)"),
            {"apiVersion":"v1","kind":"Service","metadata":{"name":"backend"},
             "spec":{"selector":{"t2lite":"backend"},"ports":[{"port":8080,"targetPort":8080}]}}]}
    kube("create","-f","-",data=json.dumps(manifest))
    kube("wait","--for=condition=Ready","pod/backend","pod/client","--timeout=70s",timeout=75)


def graph():
    observed=time.time()
    pods=json.loads(kube("get","pod","backend","client","-o","json"))["items"]
    pod_by_name={p["metadata"]["name"]:p for p in pods}
    service=json.loads(kube("get","service","backend","-o","json"))
    endpoints=json.loads(kube("get","endpointslice","-l","kubernetes.io/service-name=backend","-o","json"))["items"]
    root=pod_by_name["backend"]["metadata"]["uid"]
    client=pod_by_name["client"]["metadata"]["uid"]
    svc=service["metadata"]["uid"]
    witness=next(ep for ep in endpoints
                 if any(r.get("uid")==svc for r in ep["metadata"].get("ownerReferences",[]))
                 and any(e.get("targetRef",{}).get("uid")==root and e.get("conditions",{}).get("ready")
                         for e in ep.get("endpoints",[])))
    return {"root":root,"client":client,"service":svc,"observed_at":observed,"available_at":time.time(),
            "edges":[{"source":svc,"target":root,"relation":"routes_to","endpoint_slice_uid":witness["metadata"]["uid"]},
                     {"source":client,"target":svc,"relation":"observed_request","evidence":"baseline_probe"}]}


def incident(family,split,i,protocol,manifest):
    baseline=execute("client",PROBE,"3")
    if len(baseline)!=3 or any(r["degraded"] for r in baseline):
        raise ValueError("Baseline failed")
    topology=graph()
    cutoff=time.time()
    proc=None
    try:
        if family=="connection-backlog-pressure":
            args=["kubectl","--kubeconfig",str(TOOLS/"kubeconfig"),"--context",CTX,"-n",NS,
                  "exec","backend","--","python","-c",INJECT,family]
            proc=subprocess.Popen(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            injection=json.loads(proc.stdout.readline())
        else:
            injection=execute("backend",INJECT,family)
        post=execute("client",PROBE,"2")
    finally:
        if proc is not None:
            proc.communicate(timeout=8)
        execute("backend",INJECT,"restore-process" if family=="container-process-stop" else "normal")
    restored=execute("client",PROBE,"1")
    if not (topology["available_at"]<=cutoff<injection["accepted_at"]<post[0]["observed_at"]
            and len({p["observed_at"] for p in baseline})==3 and len(post)==2):
        raise ValueError("Cutoff or event chronology invalid")
    if any(p["degraded"] for p in restored):
        raise ValueError("Recovery observation invalid")
    # The measured binary channel has a stable-window residual of exactly zero
    # on an all-success baseline. Require consecutive positive post residuals.
    impact=int(all(p["degraded"]==1 for p in post))
    key=f"t2lite-{family}-{i:04}"
    payload={"incident_id":key,"group_id":key,"family":family,"split":split,"cluster":CTX,
             "namespace":NS,"root_uid":topology["root"],"root_label_source":"generator-truth",
             "graph_provenance":"tier-A","topology":topology,"injection":injection,
             "prediction_cutoff":cutoff,"baseline":baseline,"post_cutoff":post,"recovery":restored,
             "impact":{"client_uid":topology["client"],"value":impact,"label_source":"rule-derived",
                       "witness":"consecutive post-cutoff observed binary probe degradation"},
             "protocol_sha256":protocol,"cluster_manifest_sha256":manifest,"captured_at":utc()}
    folder=DATA/split
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{key}.json"
    blob=(json.dumps(payload,sort_keys=True)+"\n").encode()
    checksum=digest(blob)
    with path.open("xb") as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    path.with_suffix(".sha256").write_text(checksum+"  "+path.name+"\n",encoding="ascii")
    with (OUT/"T2_PRIMARY_LEDGER.jsonl").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps({"incident_id":key,"family":family,"split":split,"sha256":checksum,
                                 "eligible":True,"at":utc()})+"\n")
    print(f"Saved {key} [{split}] sha256={checksum}",flush=True)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--count", type=int, default=1)
    opts=args.parse_args()
    resource_check()
    policy=(RUN/"preregistered-v3.json").read_bytes()
    proof=(OUT/"T2_CLUSTER_MANIFEST.json").read_bytes()
    config=json.loads(policy)["family_partition"]
    amended=json.loads((OUT/"T2_V3_CLUSTER_AMENDMENT.json").read_text())
    if amended["preregistered_v3_sha256"]!=digest(policy) or amended["cluster"]!=CTX:
        raise ValueError("Cluster amendment does not match locked preregistration")
    split={f:s for s,k in (("dev","development"),("sealed","sealed")) for f in config[k]}
    if opts.count<1:
        raise ValueError("Count must be positive")
    global NS
    for number, f in enumerate(FAMILIES):
        NS = f"logrca-t2-family-{number}"
        resource_check()
        try:
            initialize()
            for i in range(opts.count):
                resource_check()
                try:
                    incident(f, split[f], i, digest(policy), digest(proof))
                except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    with (OUT / "T2_FAILURES.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"family": f, "index": i, "error": str(error), "at": utc()}) + "\n")
                    print(f"Rejected {f} {i}: {error}", flush=True)
        finally:
            command("delete", "namespace", NS, "--wait=true", "--ignore-not-found", "--timeout=60s", timeout=65)



if __name__=="__main__":
    main()
