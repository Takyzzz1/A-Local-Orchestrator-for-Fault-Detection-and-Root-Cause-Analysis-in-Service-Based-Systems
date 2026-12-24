"""Extract public deployment metadata only. No role evidence or labels enter features."""
from collections import defaultdict
import csv
import re

import yaml

from build_external_name_catalog import Source, SOURCES

DEV_REPOS={
    "ob":("GoogleCloudPlatform/microservices-demo","c7cb6d5bfd6ea3aed768634ebbcb98cb7a523712"),
    "ss":("microservices-demo/microservices-demo","9dff06fae4981921caec6a62393a6ebfce4b3e3f"),
    "tt":("FudanSELab/train-ticket","313886e99befb94be6cd45f085c98e0019f59829"),
}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def normalized(text):
    return str(text).strip().lower()


def ports(items):
    found=set()
    for p in items or []:
        if isinstance(p,dict):
            p=p.get("containerPort",p.get("target",p.get("targetPort",p.get("port",""))))
        match=re.search(r"(?:^|:)([0-9]+)(?:/(?:tcp|udp))?$",str(p))
        if match:
            found.add(int(match[1]))
    return found


def tokens(spec):
    for v in spec.get("containers",[]) or []:
        yield v


def environment(value):
    if isinstance(value,dict):
        return set(map(str,value))
    return {str(v.get("name","")) if isinstance(v,dict) else str(v).split("=",1)[0] for v in value or []}-{""}


def update(bucket,images=(),ps=(),env=(),depends=(),links=()):
    for k,vs in (("image",images),("port",ps),("env",env),("depends_on",depends),("links",links)):
        bucket[k].update(v for v in vs if v not in ("",None))


def extract(repo,commit,paths,archive_key=None):
    key=archive_key or "v2-"+repo.replace("/","-")
    SOURCES[key]=(repo,commit)
    source=Source(key)
    if callable(paths):
        paths=paths(source)
    if not paths:
        raise ValueError(f"No deployment manifests selected for {repo}")
    out=defaultdict(lambda:defaultdict(set))
    for path in paths:
        text="\n".join(source.lines(path))
        for doc in yaml.safe_load_all(text):
            if not isinstance(doc,dict):
                continue
            if "services" in doc:
                for name,v in doc["services"].items():
                    update(out[normalized(name)],images=[v.get("image")],ps=ports([*(v.get("ports") or []),*(v.get("expose") or [])]),
                           env=environment(v.get("environment")),depends=v.get("depends_on") or (),
                           links=[str(x).split(":",1)[0] for x in v.get("links",[]) or []])
                continue
            kind=doc.get("kind")
            spec=doc.get("spec") or {}
            labels=spec.get("template",{}).get("metadata",{}).get("labels",{})
            selector=spec.get("selector") or {}
            if kind in ("Deployment","StatefulSet","DaemonSet","Service"):
                keys=[doc["metadata"]["name"],labels.get("app"),labels.get("name")]
                if kind=="Service":
                    keys.extend([selector.get("app"),selector.get("name")])
                for name in {normalized(k) for k in keys if k}:
                    if kind=="Service":
                        update(out[name],ps=ports(spec.get("ports",[])))
                    else:
                        for c in tokens(spec.get("template",{}).get("spec",{})):
                            update(out[name],images=[c.get("image")],ps=ports(c.get("ports")),env=environment(c.get("env")))
    return out


def tt_deploy(source):
    return sorted(p for p in source.paths if p.startswith("deployment/kubernetes-manifests/k8s-with-istio/") and
                  p.rsplit("/",1)[-1] in ("ts-deployment-part1.yml","ts-deployment-part2.yml","ts-deployment-part3.yml")
                  and p.count("/")==3)


def dev_features(audit):
    result={}
    for name,key,paths in (("OB","ob",["release/kubernetes-manifests.yaml"]),
                           ("SS","ss",["deploy/kubernetes/complete-demo.yaml"]),("TT","tt",tt_deploy)):
        result[name]=extract(*DEV_REPOS[key],paths,key)
        for r in audit:
            if r["system"]==name and r["disposition"]=="alias" and r["raw"] in result[name]:
                for k,v in result[name][r["raw"]].items():
                    result[name][r["canonical"]][k].update(v)
    return result


def external_features(systems,keys):
    result={}
    for row in systems:
        name=row["system"]
        repo=row["repo"].removeprefix("https://github.com/")
        files=[row["manifest"]]
        if repo=="dotnet-architecture/eShopOnContainers":
            files.append("src/docker-compose.override.yml")
        result[name]=extract(repo,row["commit"],files,keys[name])
    return result


def feature(row, maps):
    name=row.get("service",row.get("canonical"))
    bucket=maps[row["system"]].get(name,{})
    return {"name":name,**{k:sorted(bucket.get(k,())) for k in ("image","port","env","depends_on","links")}}
