"""Build a compact Phase 4X checkpoint without ever reading a sealed partition."""

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/rebuild"
OUT = RUN / "phase4x"
VN = timezone(timedelta(hours=7))
CANDIDATES = ("drop_missing", "causal_center", "dynamics", "ssl", "dro", "hierarchy", "asha", "p2", "p3")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def report(now):
    table = []
    kind_accuracy = lambda m: m["candidate"]["graph"] if m else None
    for name in CANDIDATES:
        path = OUT / name / "metrics.json"
        if not path.exists():
            table.append({"name": name, "status": "PENDING"})
            continue
        r = load(path)
        m = r["metrics"]
        artifact = path.with_name("oof.csv")
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != r["oof_sha256"]:
            raise RuntimeError(f"OOF artifact changed: {name}")
        fault = m.get("fault")
        table.append({"name": name,
                      "status": "ACCEPTED AGAINST P0" if fault and fault["accepted"] and name not in {"p2","p3"}
                      else "COMPARISON" if name in {"p2","p3"} else "REJECTED",
                      "kind_raw_accuracy": kind_accuracy(m.get("kind")),
                      "fault_auc": kind_accuracy(fault),
                      "fault_paired_delta_ci": fault["paired_delta"]["ci95"] if fault else None,
                      "fault_fraction_removed": fault["fraction_of_gain_removed_by_both_controls"] if fault else None,
                      "artifact": path.relative_to(ROOT).as_posix()})
    fixed = {}
    for scope in ("26r-lofo","26r-a1"):
        p = RUN/"phase3c"/scope/"metrics.json"
        fixed[scope] = load(p)["metrics"]["graph"]
    for key, path in (("temperature",OUT/"temperature/metrics.json"),
                      ("sandbox",OUT/"T2_0900_GATE.json"),
                      ("t2_acquisition",OUT/"T2_ACQUISITION_COMPLETE.json"),
                      ("t2_noon",OUT/"T2_PASSED_1200.json"),
                      ("frozen",OUT/"freeze/manifest.json"),
                      ("holdout",OUT/"holdout/metrics.json")):
        fixed[key] = load(path) if path.exists() else None
    return {"time": now.isoformat(), "volume_free_bytes": shutil.disk_usage(ROOT).free,
            "development": table, "baseline_and_gates": fixed}


def append_missing(result):
    path = RUN / "ITERATION_LOG.csv"
    with path.open(newline="", encoding="utf-8") as f:
        keys = {(row["phase"], row["attempt"]) for row in csv.DictReader(f)}
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        for record in result["development"]:
            name = record["name"]
            if record["status"]=="PENDING" or ("4X", name if name != "p2" else "p2-two-tool") in keys:
                continue
            ci = record["fault_paired_delta_ci"]
            writer.writerow(("4X",name,record["status"].lower(),"","GATv2 single-change or prespecified comparison",
                            f"raw kind={record['kind_raw_accuracy']}; fault AUC={record['fault_auc']}",
                            f"{ci[0]:.6f} to {ci[1]:.6f}" if ci else "", "edge-free and shuffled",
                            record["artifact"], f"fraction removed={record['fault_fraction_removed']}"))
        for name, result_key, artifact in (
            ("t2-0900","sandbox","T2_0900_GATE.json"),
            ("temperature","temperature","temperature/metrics.json"),
            ("t3-freeze","frozen","freeze/manifest.json"),
            ("t3-holdout","holdout","holdout/metrics.json"),
        ):
            record = result["baseline_and_gates"][result_key]
            if record and ("4X",name) not in keys:
                writer.writerow(("4X",name,"completed","","Time gate or calibration stage",record.get("decision",""),
                                "","",f"runs/rebuild/phase4x/{artifact}",""))


def markdown(result):
    def number(value):
        return f"{value:.4f}" if value is not None else "-"

    lines = ["# Phase 4X progress", "", result["time"],
             f"Disk free {result['volume_free_bytes']/1e9:.2f} GB.", "",
             "| Development run | Decision | Raw kind accuracy | Fault AUC |",
             "| --- | --- | ---: | ---: |"]
    for row in result["development"]:
        lines.append(f"| {row['name']} | {row['status']} | {number(row.get('kind_raw_accuracy'))} | "
                     f"{number(row.get('fault_auc'))} |")
    bases = result["baseline_and_gates"]
    lines.extend(("", f"P0 LOFO fault AUC {bases['26r-lofo']['fault_auc']:.4f}. "
                 f"P0 A1 fault AUC {bases['26r-a1']['fault_auc']:.4f}.",
                 f"09:00 sandbox gate {bases['sandbox']['decision'] if bases['sandbox'] else 'pending'}.",
                 f"Frozen checkpoint manifest {'present' if bases['frozen'] else 'pending'}.",
                 f"Holdout results {'present' if bases['holdout'] else 'not recorded'}." ))
    t2 = bases.get("t2_acquisition")
    if t2:
        lines.append(f"T2-LITE completed {t2['eligible']} eligible incidents across {len(t2['by_family'])} families.")
        lines.append(f"T2 noon gate {'passed' if bases.get('t2_noon') else 'pending'}.")
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log",action="store_true")
    args=parser.parse_args()
    now=datetime.now(VN)
    result=report(now)
    folder=OUT/"reports"
    folder.mkdir(exist_ok=True)
    text=json.dumps(result,indent=2)+"\n"
    (folder/f"{now:%Y%m%d-%H%M}.json").write_bytes(text.encode())
    (folder/f"{now:%Y%m%d-%H%M}.md").write_bytes(markdown(result).encode())
    if args.log:
        append_missing(result)
    print(text)


if __name__=="__main__":
    main()
