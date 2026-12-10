"""Frozen candidate implementation for L1 classification by name and public metadata."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from name_rule_v1 import RULES, classify as v1

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CLASSES=("edge-api","security","business","data","messaging","support")
MODEL="Qwen2.5-3B-Instruct-Q4_K_M"
WEIGHTS=ROOT/"models/local"/(MODEL+".gguf")
SERVER=ROOT/"models/local/runtime/llama-server.exe"
WEIGHTS_SHA="9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94"
SERVER_SHA="11eb130a5ee5ae7091bccd3c23aad823012e40e776284bf9e1fbee65fb05a849"
TEMPERATURE=0
SEED=73
PROMPT=(HERE/"name_v2_llm_prompt.txt").read_text(encoding="utf-8-sig").strip()
MAPPING=json.loads((HERE/"name_rule_v2_mapping.json").read_text(encoding="utf-8-sig"))
SCHEMA={"type":"object","properties":{"label":{"type":"string","enum":[*CLASSES,"unknown"]},
        "tier":{"type":"string","enum":["T2","T3","T4"]},"review":{"type":"boolean"}},
        "required":["label","tier","review"],"additionalProperties":False}


def result(label,tier,review=False):
    return {"label":label,"tier":tier,"review":review,"low_confidence":tier=="T4" or label=="unknown"}


def rule(feature):
    name=feature["name"]
    matches=[label for pattern,label in RULES if re.search(pattern,name)]
    if len(matches)==1:
        return result(matches[0],"T1")
    fields={k:[str(x) for x in feature[k]] for k in ("image","port","env")}
    fields["proxy_dependency"]=(fields["env"] if (feature["depends_on"] or feature["links"])
                                  and set(feature["port"]) & {80,443,8080,8443} else [])
    for tier,mapping in (("T2",MAPPING["T2"]),("T3",MAPPING["T3"])):
        values=fields if tier=="T2" else {"name":[name]}
        labels=[]
        for field,pattern,label,_ in mapping:
            matcher=re.fullmatch if field=="port" else re.search
            if any(matcher(pattern,v,re.I) for v in values[field]):
                labels.append(label)
        if labels:
            return result(labels[0],tier,len(labels)>1)
    return result("business","T4")


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@contextmanager
def engine():
    if file_sha(WEIGHTS)!=WEIGHTS_SHA or file_sha(SERVER)!=SERVER_SHA:
        raise RuntimeError("Model or runtime differs from locked binary")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    endpoint=f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        server=subprocess.Popen([str(SERVER),"-m",str(WEIGHTS),"--alias",MODEL,"--host","127.0.0.1",
                                 "--port",str(port),"-c","1024","-t","4","-np","1","-ngl","0"],
                                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for _ in range(120):
                if server.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1600:])
                try:
                    with urlopen(endpoint+"/health",timeout=1) as health:
                        if health.status==200:
                            break
                except (URLError,TimeoutError):
                    time.sleep(.5)
            else:
                raise TimeoutError("Local inference server did not become ready")

            def llm(metadata):
                body={"model":MODEL,"messages":[{"role":"system","content":PROMPT},
                      {"role":"user","content":json.dumps(metadata,ensure_ascii=True,sort_keys=True)}],
                      "temperature":TEMPERATURE,"seed":SEED,"max_tokens":60,
                      "response_format":{"type":"json_schema","json_schema":{"name":"role","strict":True,"schema":SCHEMA}}}
                request=Request(endpoint+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
                with urlopen(request,timeout=120) as response:
                    obj=json.load(response)
                output=json.loads(obj["choices"][0]["message"]["content"])
                if set(output)!={"label","tier","review"} or output["label"] not in (*CLASSES,"unknown") or output["tier"] not in ("T2","T3","T4") or not isinstance(output["review"],bool):
                    raise ValueError("Invalid structured prediction")
                return result(output["label"],output["tier"],output["review"])
            yield llm
        finally:
            server.terminate()
            server.wait(timeout=15)
