"""Validate V5 collection and score the fixed v4 rules on V5 development."""

from collections import Counter
import json

from sklearn.metrics import average_precision_score, roc_auc_score

import collect_phase4x_v5 as v5
from collect_t2_v2 import now, sha, write_json
from train_t2_v2 import reachable


def main():
    summary = json.loads((v5.OUT/"summary.json").read_bytes())
    if not summary["eligible"]:
        return
    manifest_hash = sha((v5.OUT/"cluster_manifest.json").read_bytes())
    policy_hash = sha(v5.POLICY.read_bytes())
    seen, sealed = set(), Counter()
    records = {}
    for line in (v5.OUT/"ledger.jsonl").read_text().splitlines():
        index = json.loads(line)
        if index["id"] in seen:
            raise ValueError("Duplicate V5 incident")
        seen.add(index["id"])
        if index["split"] == "sealed":
            sealed[index["family"]] += 1
            continue
        p = v5.DATA/"dev"/(index["id"]+".json")
        blob = p.read_bytes()
        row = json.loads(blob)
        if row["split"] != "dev" or sha(blob) != index["sha256"] or (
            row["manifest_sha256"], row["policy_sha256"]
        ) != (manifest_hash, policy_hash):
            raise ValueError("Invalid development lineage")
        records.setdefault(row["family"], []).append(row)
    result = {}
    for family, rows in records.items():
        hit, adapted_hit, fault, target, predicted = [], [], [], [], []
        balance = Counter()
        for row in rows:
            candidates, root = row["candidates"], row["root_uid"]
            down = set(row["downstream"])
            balance[candidates.index(root)] += 1
            edges = [(e["source"], e["target"]) for e in row["dependency_edges"]]
            sample = row["observed_symptoms"]
            mask = down & sample.keys()
            impaired = {n for n in mask if sample[n]}
            matching = [c for c in candidates if {t for s, t in edges if s == c} == impaired]
            hit.append(matching == [root])
            distance = {c: reachable(edges, c) for c in candidates}
            matching = [c for c in candidates if (mask & distance[c].keys()) == impaired]
            adapted_hit.append(bool(mask) and matching == [root])
            for phase in ("observed_baseline", "observed_symptoms"):
                fault.append(int(any(v for n, v in row[phase].items() if n in down)))
            for n in sorted(down):
                target.append(row["impact_by_uid"][n])
                predicted.append(float(n in distance[root]))
        result[family] = {
            "rows": len(rows), "root_counts_by_slot": dict(balance),
            "direct_exact_signature_Hit@1": sum(hit)/len(hit),
            "masked_reachable_signature_Hit@1": sum(adapted_hit)/len(adapted_hit),
            "fault_any_degraded_AUC": roc_auc_score([0,1]*len(rows), fault),
            "impact_all_reachable_AP": average_precision_score(target, predicted),
            "impact_positive": sum(target), "impact_nodes": len(target),
        }
    write_json(v5.OUT/"dev_collection_qc.json", {
        "at":now().isoformat(),"development":result,"sealed_ledger_counts":dict(sealed),
        "policy_sha256":policy_hash,"manifest_sha256":manifest_hash,
    })


if __name__ == "__main__":
    main()
