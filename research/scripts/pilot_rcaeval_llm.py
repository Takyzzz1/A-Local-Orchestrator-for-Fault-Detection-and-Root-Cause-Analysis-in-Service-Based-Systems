"""Label-blind 30-case reranking pilot using local llama.cpp."""
import argparse
import hashlib
import json
import random
import socket
import subprocess
import threading
import time
from pathlib import Path

import jsonschema
import psutil
import requests

from rcaeval_disk_guard import check_resources

BASE = Path("runs/rcaeval-v2")
OUT = BASE / "llm-prep"
LOCAL = Path("models/local")
ASSETS = LOCAL / "llm-pilot"
SEED = 1305
MODELS = {
    "3B": (LOCAL / "Qwen2.5-3B-Instruct-Q4_K_M.gguf", 28),
    "7B": (ASSETS / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", 10),
}


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def prepare():
    plan = (OUT / "PLAN.md").read_text(encoding="utf-8")
    prompt = next(line[2:] for line in plan.splitlines() if line.startswith("> "))
    fence = chr(96)*3
    schema = json.loads(plan.split(fence+"json\n")[1].split(fence)[0])
    cv = BASE / "holdout-final" / "CV_PREDICTIONS_v2.jsonl"
    assert hash_file(cv) == cv.with_suffix(".sha256").read_text().strip()
    with cv.open(encoding="utf-8") as stream:
        predictions = {r["case"]:r for r in map(json.loads,stream) if r["axis"]=="system"}
    assert len(predictions)==735
    rng=random.Random(SEED)
    cases=[]
    source=BASE/"phase1-taxonomy"
    for position,case in enumerate(rng.sample(sorted(predictions),30),1):
        row=predictions[case]
        nodes={n["id"]:n for n in load(source/"inputs"/f"{case}.json")["nodes"]}
        edges=load(source/"graphs"/f"{case}.json")["edges"]
        order=sorted(zip(row["ids"],row["scores"]["RF_full"]),key=lambda x:(-x[1],x[0]))[:3]
        assert len(order)==3
        rng.shuffle(order)
        candidates=[]
        for i,(node,score) in enumerate(order,1):
            n=nodes[node]
            candidates.append(dict(id=f"C{i}",rf_score=round(score,5),
                anchor=n["anchor"],early_robust_z=n["frames"]["30"],
                incoming_protocols=sorted({p for u,v,_,p,*_ in edges if v==node}),
                outgoing_protocols=sorted({p for u,v,_,p,*_ in edges if u==node}),
                degree_in=sum(v==node for _,v,*_ in edges),degree_out=sum(u==node for u,_,*_ in edges),
                evidence_ids=[f"E{i}"]))
        cases.append(dict(pilot_case=position,payload={"candidates":candidates}))
    save(OUT/"PILOT_INPUTS.json",dict(seed=SEED,system_prompt=prompt,schema=schema,cases=cases,
                                    source_predictions_sha256=hash_file(cv)))


def validate(content,schema,candidates):
    try:
        obj=json.loads(content)
        jsonschema.validate(obj,schema)
    except (ValueError,TypeError,jsonschema.ValidationError):
        return False,"unknown" if isinstance(content,str) and content.strip().lower() in ("unknown","abstain") else "invalid"
    if obj["abstain"]:
        return not obj["ranking"],"abstain"
    lookup={x["id"]:set(x["evidence_ids"]) for x in candidates}
    rank=obj["ranking"]
    ok=len(rank)==3 and {x["candidate"] for x in rank}==set(lookup) and all(
        set(x["evidence_ids"])<=lookup[x["candidate"]] for x in rank)
    return ok,"answered" if ok else "invalid"


def run(model):
    check_resources(BASE)
    spec=load(OUT/"PILOT_INPUTS.json")
    exe,=sorted((ASSETS/"vulkan").rglob("llama-server.exe"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    weights,layers=MODELS[model]
    opts=["--model",str(weights.resolve()),"--host","127.0.0.1","--port",str(port),"--ctx-size","1536",
          "--threads","5","--parallel","1","--device","Vulkan0","--n-gpu-layers",str(layers),
          "--fit","off","--flash-attn","off"]
    calls=[]
    done=threading.Event()
    usage=dict(peak_rss_bytes=0,minimum_available_ram_bytes=None,resource_error=None)
    startup,error=None,None
    with (OUT/f"PILOT_{model}_SERVER.log").open("xb") as log:
        start=time.monotonic()
        process=subprocess.Popen([str(exe.resolve()),*opts],stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        target=psutil.Process(process.pid)

        def monitor():
            while not done.wait(.2):
                try:
                    usage["peak_rss_bytes"]=max(usage["peak_rss_bytes"],target.memory_info().rss)
                    _,available=check_resources(BASE)
                    low=usage["minimum_available_ram_bytes"]
                    usage["minimum_available_ram_bytes"]=available if low is None else min(low,available)
                except psutil.NoSuchProcess:
                    return
                except RuntimeError as exc:
                    usage["resource_error"]=str(exc)
                    process.terminate()
                    return

        thread=threading.Thread(target=monitor,daemon=True)
        thread.start()
        session=requests.Session()
        session.trust_env=False
        try:
            while time.monotonic()-start<180:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited during startup ({process.returncode})")
                try:
                    if session.get(url+"/health",timeout=1).ok:
                        startup=time.monotonic()-start
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            if startup is None:
                raise RuntimeError("Server startup timed out")
            for case in spec["cases"]:
                check_resources(BASE)
                started=time.monotonic()
                payload=dict(model="local",temperature=0,seed=SEED,max_tokens=80,messages=[
                    {"role":"system","content":spec["system_prompt"]},
                    {"role":"user","content":json.dumps(case["payload"],separators=(",",":"))}],
                    response_format={"type":"json_schema","json_schema":{"name":"rerank","strict":True,"schema":spec["schema"]}})
                try:
                    response=session.post(url+"/v1/chat/completions",json=payload,timeout=180)
                    response.raise_for_status()
                    content=response.json()["choices"][0]["message"]["content"]
                    ok,kind=validate(content,spec["schema"],case["payload"]["candidates"])
                    item=dict(valid=ok,status=kind)
                except (requests.RequestException,ValueError,KeyError,IndexError) as exc:
                    item=dict(valid=False,status="request_error",error=str(exc))
                calls.append(dict(pilot_case=case["pilot_case"],seconds=time.monotonic()-started,**item))
                print(model,case["pilot_case"],calls[-1]["status"],round(calls[-1]["seconds"],2),flush=True)
                if process.poll() is not None:
                    raise RuntimeError("Server exited during pilot")
        except (RuntimeError,OSError) as exc:
            error=str(exc)
        finally:
            done.set()
            thread.join(timeout=3)
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    save(OUT/f"PILOT_{model}.json",dict(model=model,startup_seconds=startup,attempts=calls,
                                       error=error,monitor=usage,command=opts))
    if error or len(calls)!=30:
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","3B","7B"))
    stage=parser.parse_args().stage
    prepare() if stage=="prepare" else run(stage)
