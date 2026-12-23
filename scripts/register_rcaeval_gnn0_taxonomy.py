"""Register and seal documented two-level GNN0 labels without opening an evaluation fold."""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from cryptography.fernet import Fernet

from prepare_rcaeval_phase1 import digest, opaque, rows, write_json
from rcaeval_disk_guard import check_resources

LEVELS=["edge-api","security","business","data","messaging","support"]
UNKNOWN="unknown"
BENCHMARK="https://doi.org/10.5281/zenodo.14590730"
OB="https://github.com/GoogleCloudPlatform/microservices-demo#architecture"
OB_DEP="https://github.com/GoogleCloudPlatform/microservices-demo/blob/main/release/kubernetes-manifests.yaml"
SS="https://github.com/microservices-demo/microservices-demo/blob/master/deploy/kubernetes/complete-demo.yaml"
SS_FRONT="https://github.com/microservices-demo/front-end/blob/master/api/endpoints.js"
SS_QUEUE="https://github.com/microservices-demo/queue-master#deprecated-queue-master"
TT="https://github.com/FudanSELab/train-ticket/tree/313886e99befb94be6cd45f085c98e0019f59829"
TT_DEP="https://github.com/FudanSELab/train-ticket/blob/313886e99befb94be6cd45f085c98e0019f59829/deployment/kubernetes-manifests/k8s-with-jaeger"
OB_ROLES={
    "frontend":("edge-api","storefront",OB),
    "frontend-external":("edge-api","storefront",OB_DEP+"#L584"),
    "adservice":("business","advertising",OB),
    "cartservice":("business","cart",OB),
    "checkoutservice":("business","checkout",OB),
    "currencyservice":("business","currency",OB),
    "emailservice":("business","notification",OB),
    "paymentservice":("business","payment",OB),
    "productcatalogservice":("business","catalog",OB),
    "recommendationservice":("business","recommendation",OB),
    "shippingservice":("business","shipping",OB),
    "redis-cart":("data","redis",OB_DEP+"#L842"),
    "redis":("data","redis",OB_DEP+"#L859-L868"),
    "loadgenerator":("support","loadtest",OB),
}
SS_ROLES={
    "front-end":("edge-api","storefront",SS_FRONT),
    "carts":("business","cart",SS_FRONT),
    "orders":("business","order",SS_FRONT),
    "catalogue":("business","catalog",SS_FRONT),
    "user":("security","identity",SS_FRONT+"#L25"),
    "payment":("business","payment",SS),
    "shipping":("business","shipping",SS),
    "queue-master":("messaging","shipping-queue",SS_QUEUE),
    "rabbitmq":("messaging","rabbitmq",SS),
    "rabbitmq-exporter":("support","monitoring",SS),
    "carts-db":("data","mongodb",SS),
    "orders-db":("data","mongodb",SS),
    "catalogue-db":("data","mysql","https://github.com/microservices-demo/catalogue/blob/master/cmd/cataloguesvc/main.go#L48"),
    "user-db":("data","mongodb","https://github.com/microservices-demo/user/blob/master/main.go#L47"),
    "session-db":("data","redis",SS),
}
TT_BUSINESS={
    "assurance":"insurance","avatar":"profile-image","basic":"reference-data","cancel":"cancellation",
    "consign":"consignment","consign-price":"pricing","contacts":"contacts","execute":"ticket-execution",
    "food":"food-order","inside-payment":"payment","order":"order","order-other":"order",
    "payment":"payment","preserve":"reservation","preserve-other":"reservation","price":"pricing",
    "rebook":"rebooking","route":"routing","route-plan":"trip-planning","seat":"seat-allocation",
    "station":"station","ticket-office":"ticket-information","train":"train","travel":"trip-search",
    "travel2":"trip-search","travel-plan":"trip-planning","user":"profile","voucher":"voucher",
    "delivery":"delivery","food-delivery":"delivery","station-food":"food-catalog","train-food":"food-catalog",
    "wait-order":"wait-list",
}
TT_MONGO=(
    "user","auth","route","contacts","order","order-other","config","station","train","travel","travel2",
    "price","security","inside-payment","payment","assurance","ticket-office","food-map","consign","consign-price","food",
)

def catalog():
    tt={f"ts-{service}-service":("business",function,f"{TT}/ts-{service}-service")
        for service,function in TT_BUSINESS.items()}
    for service in ("basic-info","order","route","travel","user"):
        name=f"ts-admin-{service}-service"
        tt[name]=("edge-api","admin-api",f"{TT}/{name}")
    for service,function in (("auth","login"),("security","policy"),("verification-code","verification")):
        name=f"ts-{service}-service"
        tt[name]=("security",function,f"{TT}/{name}")
    for service,function in (("config","configuration"),("notification","notification"),("news","news")):
        name=f"ts-{service}-service"
        tt[name]=("support",function,f"{TT}/{name}")
    tt.update({f"ts-{s}-mongo":("data","mongodb",f"{TT_DEP}/ts-deployment-part1.yml") for s in TT_MONGO})
    tt.update({
        "ts-voucher-mysql":("data","mysql",f"{TT_DEP}/ts-deployment-part1.yml"),
        "ts-food-map-service":("business","food-catalog",f"{TT_DEP}/ts-deployment-part2.yml"),
        "ts-ticketinfo-service":("business","ticket-information",f"{TT_DEP}/ts-deployment-part2.yml"),
        "ts-ui-dashboard":("edge-api","storefront",f"{TT}/ts-ui-dashboard"),
        "ts-gateway-service":("edge-api","gateway",f"{TT}/ts-gateway-service"),
    })
    return {"OB":OB_ROLES,"SS":SS_ROLES,"TT":tt}

def csv_out(path, columns, data):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(data)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def build(parent, out):
    check_resources(out)
    seal=read(parent/"SEAL.json")
    if digest(parent/"SEAL.json") != (parent/"SEAL.sha256").read_text().strip():
        raise ValueError("Temporal package seal changed")
    if any(parent.rglob("OPENED.json")):
        raise ValueError("An existing holdout release requires review")
    source_spec=read(parent/"SPEC.json")
    if digest(parent/"SPEC.json") != seal["SPEC.json"]:
        raise ValueError("Temporal specification changed")
    evidence=catalog()
    hierarchy={l1:sorted({f"{a}-{b}" for data in evidence.values() for a,b,_ in data.values() if a==l1})
               for l1 in LEVELS}
    spec={**source_spec,"supersedes_sha256":digest(parent/"SPEC.json"),
          "taxonomy_implementation_sha256":digest(Path(__file__)),
          "scorer_sha256":digest(Path(__file__).with_name("score_rcaeval_phase1.py")),
          "model_outputs":{**source_spec["model_outputs"],"GNN0":{
              **source_spec["model_outputs"]["GNN0"],
              "output":"L1 logits followed by L2 logits masked to the selected L1",
              "metrics":["L1 accuracy and macro-F1","end-to-end L2 accuracy and macro-F1",
                         "L2 accuracy and macro-F1 conditional on correct L1"],
          }},
          "gnn0_taxonomy":{"L1":LEVELS,"L2":hierarchy,"unknown":UNKNOWN,
              "eval_order":["L1","L2","L2_given_L1"],
              "small_class":"Within each reported cohort and level, flag <5 true node instances; separately report macro-F1 restricted to adequately supported classes. Also publish catalog support by distinct service. Mask unknown targets.",
              "protocol":"Transport is retained on graph edges only; database engine identifies a data-service function, not an edge protocol."},
          "gnn0":"Shared GATv2 trunk, architecture L1 head and L2 head conditioned on the L1 group. L = masked mean CE(L1) + masked mean CE(L2|true L1), with predicted L1 at inference."}
    out.mkdir()
    write_json(out/"SPEC.json",spec)
    (out/"SPEC.sha256").write_text(digest(out/"SPEC.json")+"\n",encoding="ascii")
    shutil.copyfile(parent/"SPEC.json",out/"TEMPORAL_PARENT_SPEC.json")
    for name in ("graphs","inputs","gnn1-inputs","sealed-targets","gnn0-targets"):
        (out/name).mkdir()
    for name,expected in seal.items():
        check_resources(out)
        f=parent/name
        if digest(f)!=expected:
            raise ValueError(f"Changed temporal artifact: {name}")
        if name in {"SPEC.json","SPEC.sha256","ROLES.csv","CHANGES.md"}:
            continue
        (out/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,out/name)
    (out/"CHANGES.md").write_text((parent/"CHANGES.md").read_text(encoding="utf-8")+
        "| GNN0 heads for legacy architecture and function classes | Six L1 classes and L2 softmax restricted to the corresponding L1; sum the masked L1 CE and conditional L2 CE | Apply the registered hierarchy and preserve unknowns as masked labels |\n",
        encoding="utf-8")
    census=defaultdict(set)
    for row in rows(out/"ALIASES.csv"):
        if row["modality"]!="log-template-schema":
            census[row["system"]].add(row["canonical"])
    for canon in evidence:
        census[canon].update(evidence[canon])
    for row in rows(parent.parent/"documented-edges.csv"):
        census[row["system"]].update((row["src"],row["dst"]))
    systems={row["case"]:row["system"] for row in rows(out/"TIMING_METADATA.csv")}
    if len(systems)!=735:
        raise ValueError("Expected 735 source cases")
    key=(out/"scorer-key").read_bytes()
    cipher=Fernet(key)
    node_counts=Counter()
    catalog_rows={}
    for case,system in sorted(systems.items()):
        check_resources(out)
        nodes=set(read(out/"graphs"/f"{case}.json")["nodes"])
        labels={}
        for name in census[system]:
            token=opaque(key,f"{case}:{name}")
            if token not in nodes:
                continue
            label=evidence[system].get(name)
            if label:
                l1,small,url=label
                l2=f"{l1}-{small}"
                prov="documented-architecture"
                note="Component role from linked public architecture or deployment"
            else:
                l1=l2=UNKNOWN
                url={"OB":OB,"SS":SS,"TT":TT}[system]
                prov=UNKNOWN
                note="Consulted source did not establish the role of this exact identifier"
            labels[token]={"L1":l1,"L2":l2,"source_url":url,"label_source":prov}
            catalog_rows[system,name]=(system,name,l1,l2,prov,url,note)
            node_counts[system,name]+=1
        if set(labels)!=nodes:
            raise ValueError(f"Unmapped masked node in {case}")
        (out/"gnn0-targets"/f"{case}.bin").write_bytes(cipher.encrypt(json.dumps(labels,sort_keys=True).encode()))
    csv_out(out/"ROLES.csv",["system","service","L1","L2","label_source","source_url","evidence_note","node_instances"],
            [(*value,node_counts[key_]) for key_,value in sorted(catalog_rows.items())])
    dist=[]
    for system in sorted(census):
        subset=[x for x in catalog_rows.values() if x[0]==system]
        for level,classes,index in (("L1",LEVELS,2),("L2",sorted({x for names in hierarchy.values() for x in names}),3)):
            for name in [*classes,UNKNOWN]:
                count=sum(x[index]==name for x in subset)
                instances=sum(node_counts[system,x[1]] for x in subset if x[index]==name)
                dist.append((system,level,name,count,instances,count==0,0<count<5,0<instances<5))
    csv_out(out/"GNN0_DISTRIBUTION.csv",["system","level","label","unique_services","node_instances",
            "absent","fewer_than_5_services","fewer_than_5_node_instances"],dist)
    files=sorted(f for f in out.rglob("*") if f.is_file())
    write_json(out/"SEAL.json",{f.relative_to(out).as_posix():digest(f) for f in files})
    (out/"SEAL.sha256").write_text(digest(out/"SEAL.json")+"\n",encoding="ascii")
    print(f"Sealed {len(systems)} cases and {len(catalog_rows)} unique system/service identities.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    build(a.parent,a.output)
