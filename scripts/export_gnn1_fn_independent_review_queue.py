"""Export exact GNN1 false-negative proposal rows for human independent review."""
from __future__ import annotations
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/gnn012-common-dkg-26-v1"
RUNS=DATA/"runs"
OUT=RUNS/"critique-followup-v7/gnn1-fn-independent-review-queue.csv"

def main():
    if OUT.exists(): raise FileExistsError(OUT)
    report=json.loads((RUNS/"gnn1-missingness-audit-v2/report.json").read_text(encoding="utf-8"))
    proposals=list(csv.DictReader((DATA/"label-review.csv").open(newline="",encoding="utf-8-sig")))
    keys={(r["split"],r["group_id"],r["target_entity_id"],r["target_entity_class"],float(r["prediction_time"])):r for r in proposals}
    scores=list(csv.DictReader((RUNS/"gnn1-direct-evaluation-v2/predictions.csv").open(newline="",encoding="utf-8-sig")))
    out=[]
    for err in report["label_review_error_lists"]["false_negatives_at_0_5"]:
        matches=[r for r in scores if r["split"]=="validation" and r["group_id"]==err["group_id"]
            and r["target_entity_id"]==err["target_entity_id"] and r["target_entity_class"]==err["target_entity_class"]
            and r["label"]=="1" and abs(float(r["probability"])-float(err["fault_probability"]))<1e-10]
        if len(matches)!=1: raise ValueError(f"Could not uniquely resolve FN source row: {err['group_id']} {err['target_entity_id']}")
        s=matches[0];k=(s["split"],s["group_id"],s["target_entity_id"],s["target_entity_class"],float(s["prediction_time"]))
        proposal=keys[k]
        out.append({"split":s["split"],"group_id":s["group_id"],"target_entity_id":s["target_entity_id"],
            "target_entity_class":s["target_entity_class"],"prediction_time":s["prediction_time"],
            "fault_probability":s["probability"],"proposed_label":proposal["proposed_label"],
            "label_pointer":proposal["label_pointer"],"source_bundle":proposal["source_bundle"],
            "source_file":proposal["source_file"],"source_sha256":proposal["source_sha256"],
            "base_observed_channel_window_count":err["base_observed_channel_window_count"],
            "precutoff_observed_windows":err["precutoff_observed_windows"],
            "observed_context_sources_count":err["observed_context_sources_count"],
            "independent_review":"pending","reviewer_id":"","reviewed_at":"","decision":"","review_evidence":""})
    fields=list(out[0])
    with OUT.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(out)
    print(json.dumps({"output":str(OUT),"rows":len(out),"independent_review":"pending"},indent=2))
if __name__=="__main__":main()
