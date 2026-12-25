"""Audit the selected Validation false negatives and false positives against frozen sources."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from diagnose_gnn1_sandbox_proxy import write_csv
from gnn1_precutoff_telemetry import observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "results"
    report = json.loads((args.diagnostics / "report.json").read_bytes())
    point = report["models"]["gru_only"]["validation_false_alarm_budgets"]["0.1"]
    threshold = point["threshold"]
    rows = []
    with (args.diagnostics / "validation-predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "gru_only":
                continue
            if row["split"] != "validation":
                raise ValueError("Only Validation predictions are allowed")
            truth, predicted = int(row["reference_label"]), float(row["score"]) >= threshold
            if truth == predicted:
                continue
            outcome = "FN" if truth else "FP"
            bundle = (root / row["source_bundle"]).resolve()
            path = (bundle / row["source_file"]).resolve()
            if bundle.parent != root.resolve() or path.parent != bundle:
                raise ValueError("Source path escapes its bundle")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError("Source checksum changed")
            trace = json.loads(raw)
            if (trace["split"], trace["group_id"]) != (row["split"], row["group_id"]):
                raise ValueError("Source split/group mismatch")
            witness = trace
            for segment in row["label_pointer"].strip("/").split("/"):
                witness = witness[int(segment)] if isinstance(witness, list) else witness[segment]
            cutoff = float(row["prediction_time"])
            available = witness.get("available_at")
            observed = witness.get("observed_at")
            status = ("proxy_timed_pending_independent" if observed is not None and available is not None
                      and observed <= available < cutoff else "unknown_unverified_witness_time")
            events = [entry for entry in observations(trace, row) if cutoff - 900 <= entry[1] <= entry[2] < cutoff]
            failed = [entry for entry in events if entry[3]]
            telemetry = ("earlier_failed_observation" if failed else "earlier_observation_no_failure"
                         if events else "no_supported_earlier_direct_observation")
            probe_kind = trace.get("scenario_id") or trace.get("intervention") or row["source_bundle"]
            if not isinstance(probe_kind, str):
                probe_kind = row["source_bundle"]
            rows.append({
                **row, "error": outcome, "probe_source": probe_kind, "witness_status": status,
                "witness_observed_at": observed, "witness_available_at": available,
                "telemetry_status": telemetry, "earlier_observations": len(events),
                "earlier_failures": len(failed),
                "first_prior_failure_at": min((event[1] for event in failed), default=""),
                "last_prior_failure_at": max((event[1] for event in failed), default=""),
            })
    if Counter(row["error"] for row in rows) != {"FN": point["fn"], "FP": point["fp"]}:
        raise ValueError("Audited errors do not match the frozen operating point")
    keys = ("error", "target_entity_class", "probe_source", "telemetry_status", "witness_status")
    counts = Counter(tuple(row[key] for key in keys) for row in rows)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "error-evidence.csv", rows)
    write_csv(args.output / "error-coverage-by-class-probe.csv",
              [{**dict(zip(keys, key)), "count": n} for key, n in sorted(counts.items())])
    (args.output / "report.json").write_text(json.dumps({
        "threshold": threshold, "errors": dict(Counter(row["error"] for row in rows)),
        "telemetry_by_error": {kind: dict(Counter(row["telemetry_status"] for row in rows if row["error"] == kind))
                               for kind in ("FN", "FP")},
        "witness_status": dict(Counter(row["witness_status"] for row in rows)),
        "test_materialized": False,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
