"""Audit parent-linked service pairs without assigning a protocol from span names."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

from rcaeval_disk_guard import check_resources

OB_ARCHITECTURE = "https://github.com/GoogleCloudPlatform/microservices-demo#architecture"
OB_GRPC_SERVICES = {
    "frontend", "frontendservice", "checkoutservice", "currencyservice", "emailservice",
    "paymentservice", "productcatalogservice", "recommendationservice", "adservice",
    "cartservice", "shippingservice",
}


def observed(path):
    spans = pl.scan_parquet(path).select("traceID", "spanID", "parentSpanID", "serviceName")
    spans = spans.filter(
        pl.all_horizontal(*(pl.col(name).is_not_null() & (pl.col(name) != "")
                            for name in ("traceID", "spanID", "serviceName")))
    )
    parents = (spans.group_by("traceID", "spanID")
               .agg(pl.col("serviceName").first().alias("src"), pl.col("serviceName").n_unique().alias("services"))
               .filter(pl.col("services") == 1).drop("services").rename({"spanID": "parentSpanID"}))
    pairs = (spans.filter(pl.col("parentSpanID") != pl.col("spanID"))
             .join(parents, on=["traceID", "parentSpanID"], how="inner")
             .rename({"serviceName": "dst"})
             .filter(pl.col("src") != pl.col("dst"))
             .unique(["traceID", "spanID", "src", "dst"])
             .group_by("src", "dst").len())
    return pairs.collect(engine="streaming").iter_rows()


def inventory(root):
    output = root / "EDGE_INVENTORY.csv"
    counts = Counter()
    supported_cases = Counter()
    for path in sorted(root.glob("parquet-*/dataset=*/system=*/case_id=*/traces.parquet")):
        if not (path.parents[3] / "MANIFEST.csv").is_file():
            continue
        check_resources(root)
        system = path.parent.parent.name.split("=", 1)[1]
        for src, dst, spans in observed(path):
            counts[system, src, dst] += spans
            supported_cases[system, src, dst] += 1
    with (root / "documented-edges.csv").open(newline="", encoding="utf-8") as stream:
        documented = list(csv.DictReader(stream))
    protocols = defaultdict(dict)
    tt_evidence = root / "tt-protocol-evidence.csv"
    if tt_evidence.is_file():
        with tt_evidence.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                protocols[row["system"], row["src"], row["dst"]][row["protocol"]] = row["evidence_url"]
    temporary = output.with_suffix(".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        fields = ["system", "src", "dst", "edge_source", "protocol", "evidence_url",
                  "matched_spans", "supporting_cases"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(documented)
        for key, spans in sorted(counts.items()):
            system, src, dst = key
            grpc_documented = system == "OB" and {src, dst} <= OB_GRPC_SERVICES
            candidates = protocols[key]
            protocol, source = next(iter(candidates.items())) if len(candidates) == 1 else ("", "")
            if grpc_documented:
                protocol, source = "gRPC", OB_ARCHITECTURE
            writer.writerow(dict(system=system, src=src, dst=dst, edge_source="observed",
                                 protocol=protocol, evidence_url=source,
                                 matched_spans=spans, supporting_cases=supported_cases[key]))
    temporary.replace(output)
    write_span_inventory(root)


def write_span_inventory(root):
    span_inventory = root / "SPAN_INVENTORY.csv"
    temporary = span_inventory.with_suffix(".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subset", "case_id", "member", "status", "rows", "columns"])
        for path in sorted(root.glob("parquet-*/validation.json")):
            if not (path.parent / "MANIFEST.csv").is_file():
                continue
            for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
                subset = f'{case["dataset"]}-{case["system"]}'
                case_id = case["case_id"]
                table = case["tables"].get("traces.csv")
                if table is None:
                    writer.writerow([subset, case_id, "", "absent", 0, ""])
                    continue
                repetition = case_id.rsplit("_", 1)[-1]
                fault = case.get("source_fault_type", case["fault_type"])
                member = f'{subset}/{case["root_service"]}_{fault}/{repetition}/traces.csv'
                writer.writerow([subset, case_id, member, "present" if table["rows"] else "header-only",
                                 table["rows"], json.dumps(table["columns"])])
    temporary.replace(span_inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--span-only", action="store_true", help="Refresh the per-case source file inventory without rescanning edges")
    args = parser.parse_args()
    if args.span_only:
        write_span_inventory(args.destination)
    else:
        inventory(args.destination)
