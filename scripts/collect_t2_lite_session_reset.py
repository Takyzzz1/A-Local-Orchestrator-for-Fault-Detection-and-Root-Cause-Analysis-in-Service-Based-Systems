"""Collect the sixth preregistered T2-LITE family with an actual TCP session reset."""

import argparse
import json
import os
import subprocess
import time

import collect_t2_lite_single_node as base

FAMILY="persistent-client-session-reset"
SERVER=r"""
import os,socket,struct,threading,time
sessions=set()
lock=threading.Lock()
def echo(conn):
    with lock:sessions.add(conn)
    try:
        while True:
            data=conn.recv(64)
            if not data:break
            conn.sendall(b'OK')
    except OSError:pass
    finally:
        with lock:sessions.discard(conn)
        conn.close()
server=socket.socket()
server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
server.bind(('0.0.0.0',8080))
server.listen()
server.settimeout(.035)
open('/tmp/server.pid','w').write(str(os.getpid()))
last=''
while True:
    try:token=open('/tmp/reset').read()
    except FileNotFoundError:token=''
    if token and token!=last:
        with lock:
            for c in list(sessions):
                c.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0))
                try: c.shutdown(socket.SHUT_RDWR)
                except OSError: pass
                c.close()
        last=token
        open('/tmp/ack','w').write(token)
    try:c,_=server.accept()
    except TimeoutError:continue
    threading.Thread(target=echo,args=(c,),daemon=True).start()
"""
INJECT=r"""
import json,os,sys,time
token=sys.argv[1]
with open('/tmp/pending','w') as f:f.write(token)
os.replace('/tmp/pending','/tmp/reset')
until=time.monotonic()+3
while time.monotonic()<until:
    try: ack=open('/tmp/ack').read()
    except FileNotFoundError:ack=''
    if ack==token:
        print(json.dumps({'mode':'persistent-client-session-reset','accepted_at':time.time(),
                          'pid':int(open('/tmp/server.pid').read())}));break
    time.sleep(.025)
else:raise RuntimeError('No reset acknowledgement')
"""
CLIENT=r"""
import json,socket,time
def read(s):
    t=time.time()
    try:
        s.sendall(b'ping')
        ok=s.recv(2)==b'OK'
    except OSError:ok=False
    return {'observed_at':t,'available_at':time.time(),'degraded':int(not ok)}
with socket.create_connection(('backend',8080),timeout=.7) as s:
    s.settimeout(.7)
    baseline=[read(s) for _ in range(3)]
    print(json.dumps(baseline),flush=True)
    input()
    post=[read(s) for _ in range(2)]
    print(json.dumps(post),flush=True)
with socket.create_connection(('backend',8080),timeout=.7) as s:
    s.settimeout(.7)
    print(json.dumps([read(s)]),flush=True)
"""


def collect(index, protocol, manifest):
    args=["kubectl","--kubeconfig",str(base.TOOLS/"kubeconfig"),"--context",base.CTX,
          "-n",base.NS,"exec","-i","client","--","python","-c",CLIENT]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as p:
        try:
            pre=json.loads(p.stdout.readline())
            if len(pre)!=3 or any(x["degraded"] for x in pre):
                raise ValueError("Initial persistent session failed")
            graph=base.graph()
            cutoff=time.time()
            injection=base.execute("backend",INJECT,str(index))
            lines,_=p.communicate("\n",timeout=8)
            if p.returncode:
                raise RuntimeError("Client process failed")
            after,recovered=map(json.loads,lines.splitlines())
        finally:
            if p.poll() is None:
                p.kill()
    if (len(after)!=2 or len(recovered)!=1 or recovered[0]["degraded"] or
            not graph["available_at"]<=cutoff<injection["accepted_at"]<after[0]["observed_at"]):
        raise ValueError("Session reset evidence or cutoff invalid")
    key=f"t2lite-{FAMILY}-{index:04}"
    row={"incident_id":key,"group_id":key,"family":FAMILY,"split":"dev","cluster":base.CTX,
         "namespace":base.NS,"root_uid":graph["root"],"root_label_source":"generator-truth",
         "graph_provenance":"tier-A","topology":graph,"injection":injection,
         "prediction_cutoff":cutoff,"baseline":pre,"post_cutoff":after,"recovery":recovered,
         "impact":{"client_uid":graph["client"],"value":int(all(x["degraded"] for x in after)),
                   "label_source":"rule-derived","witness":"same TCP session before and after acknowledged reset"},
         "protocol_sha256":protocol,"cluster_manifest_sha256":manifest,"captured_at":base.utc()}
    data=(json.dumps(row,sort_keys=True)+"\n").encode()
    digest=base.digest(data)
    path=base.DATA/"dev"/(key+".json")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path.with_suffix(".sha256").write_text(digest+"  "+path.name+"\n",encoding="ascii")
    with (base.OUT/"T2_PRIMARY_LEDGER.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"incident_id":key,"family":FAMILY,"split":"dev","sha256":digest,
                            "eligible":True,"at":base.utc()})+"\n")
    print("Saved",key,digest,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=24)
    args=parser.parse_args()
    base.resource_check()
    p=(base.RUN/"preregistered-v3.json").read_bytes()
    if FAMILY not in json.loads(p)["family_partition"]["development"]:
        raise ValueError("Family assignment mismatch")
    m=(base.OUT/"T2_CLUSTER_MANIFEST.json").read_bytes()
    base.NS="logrca-t2-family-session"
    base.SERVER=SERVER
    try:
        base.initialize()
        for i in range(args.count):
            base.resource_check()
            collect(i,base.digest(p),base.digest(m))
    finally:
        base.command("delete","namespace",base.NS,"--ignore-not-found","--wait=true","--timeout=55s",timeout=60)

if __name__=="__main__":
    main()
