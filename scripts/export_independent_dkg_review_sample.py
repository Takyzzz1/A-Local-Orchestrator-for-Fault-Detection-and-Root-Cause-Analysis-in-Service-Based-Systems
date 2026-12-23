"""Export a fixed-size reviewer queue with exact witness lineage and blank decisions."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict

import torch

from audit_gnn0_bundle_family_cv import family, norm_group
from run_gnn1_signal_vs_artifact import CASCADE, CONTEXT_GROUPS, DATASET, PRE_FEATURES
from train_gnn2_dkg_26_proxy import build_gnn1_data

SEED = 20261203
ROOT_CLASSES = {"Gateway", "Ingress", "NetworkPolicy", "HorizontalPodAutoscaler"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["split"], row["group_id"], row["target_entity_id"], float(row["prediction_time"])


def fill_sample(strata, required, total, seed):
    rng = random.Random(seed)
    bins = {k: sorted(v) for k, v in sorted(strata.items())}
    selected = set(required)
    if len(required) > total or total > sum(map(len,bins.values())):
        raise ValueError("Requested count conflicts with mandatory rows or population")
    while len(selected) < total:
        eligible = {k: [i for i in v if i not in selected] for k,v in bins.items()}
        open_bins = [k for k,v in eligible.items() if v]
        # Largest quota deficit after accounting for mandatory oversampling and one row per feasible stratum.
        def deficit(k):
            taken = len(bins[k])-len(eligible[k])
            return (taken == 0, total*len(bins[k])/sum(map(len,bins.values()))-taken)
        chosen = max(open_bins,key=deficit)
        selected.add(rng.choice(eligible[chosen]))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="independent-review-sample-v1")
    args = parser.parse_args()
    runs = DATASET / "runs"
    out = runs / args.output
    if out.exists() or out.parent != runs:
        raise ValueError("Choose a new run directory name")
    source = json.loads((DATASET/"report.json").read_bytes())
    classes = sorted(set(source["classes"])-{"Host"})
    data, _, approvals, _, _ = build_gnn1_data(DATASET, classes)
    offset = len(source["model_feature_columns"])+len(PRE_FEATURES)
    starts = []
    for columns in CONTEXT_GROUPS.values():
        starts.append(offset)
        offset += len(columns)
    observed = {}
    for split, records in data.items():
        metadata = [row for row,_ in approvals if row["split"] == split]
        for (frames, _, group),row in zip(records,metadata,strict=True):
            assert row["group_id"] == group
            observed[key(row)] = any(bool((f.node_features[f.target_rows[0],starts] < .5).any()) for f in frames)
    proposals = read_csv(DATASET/"label-review.csv")
    by_id = {key(row):i for i,row in enumerate(proposals)}
    assert len(by_id)==len(proposals)==len(observed)==1400
    fn = read_csv(runs/"critique-followup-v7/gnn1-fn-independent-review-queue.csv")
    false_negatives = {by_id[key(row)] for row in fn}
    scores = read_csv(runs/"gnn1-direct-evaluation-v2/predictions.csv")
    tp = {by_id[key(r)] for r in scores if r["split"]=="validation" and r["label"]=="1"
          and float(r["probability"]) >= .5 and not observed[key(r)]}
    validation_context = {i for i,r in enumerate(proposals) if r["split"]=="validation" and observed[key(r)]}
    assert (len(false_negatives),len(tp),len(validation_context)) == (111,15,186)
    cases = torch.load(CASCADE/"rank-cases.pt",map_location="cpu",weights_only=True)
    train_keys = {norm_group(c["group_id"]) for c in cases["train"]}
    exact_roots = set()
    for c in cases["validation"]:
        j = c["root_index"]
        if norm_group(c["group_id"]) not in train_keys and c["candidate_classes"][j] in ROOT_CLASSES:
            exact_roots.add((c["group_id"],c["candidate_ids"][j]))
    roots = {i for i,r in enumerate(proposals) if r["split"]=="validation" and r["proposed_label"]=="fault"
             and (r["group_id"],r["target_entity_id"]) in exact_roots}
    assert len(exact_roots) == len(roots) == 24
    strata = defaultdict(list)
    features = {}
    for i,row in enumerate(proposals):
        strata_key = (row["target_entity_class"],row["proposed_label"],observed[key(row)],family(row["source_bundle"]))
        strata[strata_key].append(i)
        features[i] = strata_key
    mandatory = false_negatives|tp|roots
    picked = fill_sample(strata,mandatory,210,SEED)
    assert picked&validation_context
    sample = []
    manifest = json.loads((DATASET/"shared-dataset-manifest.json").read_bytes())
    for i in sorted(picked):
        row = proposals[i]
        assert row["source_bundle"] in manifest["source_manifests_sha256"]
        record = {name:row[name] for name in ("split","group_id","target_entity_id","target_entity_class",
            "prediction_time","proposed_label","source_file","source_sha256","source_bundle")}
        record.update(witness_pointer=row["label_pointer"], has_context=str(features[i][2]).lower(),
                      bundle_family=features[i][3], reviewer_id="",reviewed_at="",decision="",review_evidence="")
        sample.append(record)
    counts = Counter(features[i] for i in picked)
    out.mkdir()
    with (out/"review-sample.csv").open("x",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(sample[0]))
        writer.writeheader()
        writer.writerows(sample)
    report = {"status":"development proxy, không phải Test","seed":SEED,"rows":len(sample),"population":1400,
              "mandatory_unique":len(mandatory),"false_negatives":len(false_negatives),"no_context_true_positives":len(tp),
              "unmatched_key_root_incidents":len(roots),"validation_context_sample":len(picked&validation_context),
              "strata_population":len(strata),"strata_sample":len(counts),
              "strata":[{"stratum":k,"population":len(v),"sample":counts[k]} for k,v in sorted(strata.items())],
              "ci":"Not applicable: this is a review sampling design with mandatory enrichment, no adjudicated outcomes."}
    (out/"sample-summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    protocol = f"""# Quy trình duyệt độc lập

Mẫu {len(sample)}/1.400 dòng, seed {SEED}, từ cả Train và Validation. Development proxy, không phải Test.
Mẫu gồm 111 FN, 15 fault không-context được bắt đúng tại ngưỡng lịch sử 0,5,
24 incident root khóa chưa thấy và {len(picked&validation_context)}/186 dòng Validation có context.
Các nhóm bắt buộc có thể giao nhau. Phần còn lại ưu tiên lớp × nhãn × có context × họ bundle chưa có mẫu,
sau đó chọn theo thiếu hụt quota. Không dùng tỷ lệ duyệt thô của mẫu giàu ca khó để suy rộng toàn cohort.

1. Điều phối viên tạo bản làm việc và ẩn nhãn đề xuất, witness, mã pha và dự đoán mô hình ở lượt đầu.
   Người duyệt chỉ xem telemetry và bản ghi DKG đúng UID/group có `observed_at ≤ available_at < cutoff` cho từng cửa sổ.
   Ghi timestamp và locator, xác định trạng thái fault/normal hoặc thiếu bằng chứng. Không suy từ tên kịch bản hay thứ tự pha.
2. Mở witness ở lượt hai, kiểm SHA-256 tệp gốc dưới `results/<source_bundle>/<source_file>`.
   Kiểm tra witness xác nhận gì, nó có sẵn trước cutoff hay chỉ sau cutoff, và kết luận có thay đổi không.
   Với root, phân biệt điểm được tiêm lỗi và nguyên nhân có bằng chứng; giữ trạng thái thiếu bằng chứng nếu cần.
3. Hai người duyệt độc lập. Ghi reviewer ID, thời điểm UTC, quyết định `confirm`, `revise` hoặc `insufficient_evidence`,
   và bằng chứng có locator/timestamp. Nếu bất đồng, người thứ ba xử lý, lưu cả hai nhận định gốc và lý do quyết định cuối.
   Giữ CSV xuất ban đầu làm bản gốc. Lưu kết quả duyệt vào bản làm việc riêng.
"""
    (out/"REVIEW_PROTOCOL.md").write_text(protocol,encoding="utf-8")


if __name__ == "__main__":
    main()
