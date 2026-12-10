"""Seal distinct anonymous model views after RCAEval case preparation."""
import argparse
import hashlib
import hmac
import json
import shutil
from pathlib import Path

from cryptography.fernet import Fernet

from prepare_rcaeval_phase1 import digest, write_json
from rcaeval_disk_guard import check_resources


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def finalize(source, output):
    check_resources(output)
    seal = read(source/"SEAL.json")
    if (digest(source/"SEAL.json") != (source/"SEAL.sha256").read_text().strip()
            or digest(source/"SPEC.json") != seal["SPEC.json"]):
        raise ValueError("Preparation seal mismatch")
    output.mkdir()
    spec = read(source/"SPEC.json")
    spec.update(preparation_spec_sha256=digest(source/"SPEC.json"),
                scorer_sha256=digest(Path(__file__).with_name("score_rcaeval_phase1.py")),
                blinding_implementation_sha256=digest(Path(__file__)),
                gnn1_model_view="Separate gnn1-inputs package. Two anonymous slots shuffled independently by case with HMAC. Consume each slot independently and omit slot ID, case ID and time from model features.",
                model_outputs={
                    "GNN0":{"output":"architecture and function logits per node","depth":[2,3],"metrics":["accuracy","macro-F1"]},
                    "GNN1":{"output":"fault probability for an anonymous window","depth":[2,3],"metrics":["AUC","FAR"]},
                    "GNN2":{"output":"one root ranking score per candidate node","depth":[2,3,4,6],"metrics":["Hit@1","Hit@3","MRR"]},
                    "GNN-P":{"output":"impact probability and optional onset in seconds per node","depth":[2,3,4,6],"metrics":["AP","onset MAE"]},
                },
                phase2={"backbone":"GATv2 on DKG","seed":[1305,1306,1307],"strategies":["P0","P2","P3"],
                        "selection":"Internal dev LOFO only. Use L2 when the paired 95% CI contains zero.",
                        "gates":"P2/P3 must improve P0 on dev with a positive paired interval, show graph contribution, preserve the weakest family and confirm on unopened holdout.",
                        "gnn3":"Exploratory. RCAEval provides no verified action/outcome labels."})
    write_json(output/"SPEC.json",spec)
    (output/"SPEC.sha256").write_text(digest(output/"SPEC.json")+"\n",encoding="ascii")
    shutil.copyfile(source/"SPEC.json",output/"PREPARATION_SPEC.json")
    (output/"PREPARATION_SPEC.sha256").write_text(spec["preparation_spec_sha256"]+"\n",encoding="ascii")
    source_key=Fernet((source/"scorer-key").read_bytes())
    key=Fernet.generate_key()
    (output/"scorer-key").write_bytes(key)
    target_cipher=Fernet(key)
    for name in ("inputs","gnn1-inputs","sealed-targets"):
        (output/name).mkdir()
    for name in ("ALIASES.csv","ROLES.csv","GRAPH_STATS.csv","CUTOFF_EDGES.csv","CUTOFF_AUDIT.csv",
                 "FOLDS.csv","SUMMARY.json","CHANGES.md"):
        if name in seal and digest(source/name)!=seal[name]:
            raise ValueError(f"Changed source artifact {name}")
        shutil.copyfile(source/name,output/name)
    for file in sorted((source/"inputs").glob("*.json")):
        check_resources(output)
        case=file.stem
        target=source/"sealed-targets"/f"{case}.bin"
        for item in (file,target):
            if digest(item)!=seal[item.relative_to(source).as_posix()]:
                raise ValueError(f"Changed case artifact {case}")
        graph=read(file)
        labels=json.loads(source_key.decrypt(target.read_bytes()))
        order=("normal","early") if hmac.digest(key,case.encode(),hashlib.sha256)[0] % 2 == 0 else ("early","normal")
        if labels["gnn1"]:
            labels["gnn1"]=[int(window=="early") for window in order]
        write_json(output/"gnn1-inputs"/file.name,{
            "case":case,"nodes":[{"id":node["id"],"values":[node[window] for window in order]} for node in graph["nodes"]],
            "edges":graph["edges"]
        })
        for node in graph["nodes"]:
            del node["normal"]
        write_json(output/"inputs"/file.name,graph)
        (output/"sealed-targets"/target.name).write_bytes(target_cipher.encrypt(json.dumps(labels).encode()))
    files = [path for path in output.rglob("*") if path.is_file()]
    write_json(output/"SEAL.json",{path.relative_to(output).as_posix():digest(path) for path in files})
    (output/"SEAL.sha256").write_text(digest(output/"SEAL.json")+"\n",encoding="ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    finalize(args.source,args.output)
