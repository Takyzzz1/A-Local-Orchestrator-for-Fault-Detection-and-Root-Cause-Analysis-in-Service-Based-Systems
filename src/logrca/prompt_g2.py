"""Presentation and safety policy for Prompt G2 recommendations."""

from functools import lru_cache

import yaml

from logrca.prompt_g import PLAYBOOK, recommend_snapshot as frozen_evidence


@lru_cache(maxsize=1)
def general():
    return yaml.safe_load(PLAYBOOK.with_name("playbook_g2_vi.yaml").read_text(encoding="utf-8-sig"))


def confidence_text(value):
    return "> 99%" if value >= 0.995 else f"{value:.1%}"


def recommend_snapshot(analysis, snapshot):
    result = frozen_evidence(analysis, snapshot)
    root = analysis["stages"]["root"]
    node = root.get("root")
    if root.get("abstain", True) or node is None:
        return result
    service = analysis["names"][node]
    result["conclusion"] = (
        f"T2 nghi dịch vụ {service}. Độ tin cậy của T2: {confidence_text(root['confidence'])}."
    )
    result["evidence"][0]["text"] = result["conclusion"]
    for evidence in result["evidence"]:
        if evidence["source"] == "T4a":
            # The legacy view stores the first seven values as log1p of clipped z.
            metric, separator, value = evidence["text"].partition(": robust z = ")
            if separator:
                score = float(value.rstrip("."))
                evidence["text"] = f"{metric}: robust z = {min(score, 30):.1f}."

    result["checks"] = [dict(text=x, source="playbook/chung") for x in general()["checks"]]
    result["actions"] = [dict(x, source="playbook/chung") for x in general()["actions"]]
    result["certainty"] = "T2 có ứng viên. T4a chưa xác định họ lỗi."
    if service.startswith("svc-") and service[4:].isdigit():
        result["identity_note"] = (
            "Fixture dùng định danh ẩn danh để giữ nguyên ánh xạ đã khóa của ca development."
        )
    raw = snapshot.get("diagnostic_evidence", {}).get(str(node), [])
    if raw:
        result["evidence"] = [e for e in result["evidence"] if e["source"] != "T4a"]
        for item in raw[:3]:
            offset = item.get("onset")
            score = item["z"]
            display = f"robust z = {score:.1f}" if score < 30 else "robust z ≥ 30 (chạm trần)"
            window = (
                f"Khung đầu vượt ngưỡng: [{offset:+g}, {offset + 15:+g}) s"
                if offset is not None
                else "Chưa có khung vượt ngưỡng"
            )
            details = ""
            first = item.get("first_observed_offset")
            if first is not None:
                details = (
                    f" · Trung vị nền {item['baseline_median']:.4g}, "
                    f"trung vị khung {item['window_median']:.4g}"
                    f" · Mẫu đầu vượt ngưỡng trong khung: {item['first_observed_value']:.4g} tại {first:+g} s"
                )
            result["evidence"].append(
                dict(
                    source="Metric sớm",
                    text=f"{item['metric']}: {display} · {window}{details}.",
                    tooltip="Các mốc tính từ đầu cửa sổ quan sát. Khung vượt ngưỡng tính trên trung vị; "
                    "mẫu vượt ngưỡng là giá trị quan sát, chưa xác định được thời điểm lỗi thực sự bắt đầu.",
                )
            )
    logs = snapshot.get("diagnostic_logs", {})
    excerpt = logs.get(str(node)) if isinstance(logs, dict) else None
    if isinstance(excerpt, str) and excerpt.strip():
        result["evidence"].append(dict(source="Log lỗi sớm", text=excerpt.strip()[:280]))
    else:
        result["log_note"] = "Snapshot chưa có log lỗi theo dịch vụ đủ điều kiện hiển thị."
    groups = {}
    for row in analysis.get("impact_primary", analysis["stages"]["impact"]).get("rows", []):
        if row.get("abstain") or not row.get("affected"):
            continue
        name = analysis["names"][row["node"]]
        entry = groups.setdefault(
            name,
            dict(source="TP", service=name, horizon=row["horizon"], confidence=row["confidence"]),
        )
        entry["horizon"] = min(entry["horizon"], row["horizon"])
        entry["confidence"] = max(entry["confidence"], row["confidence"])
    watches = sorted(groups.values(), key=lambda d: (-d["confidence"], d["service"]))
    result["watch"], result["watch_more"] = watches[:5], watches[5:]
    return result


FAMILY_CERTAINTY = {
    True: "Họ lỗi LR ở mức chắc chắn cao theo ngưỡng của fold.",
    False: "Họ lỗi LR có xác suất cao nhất, cần kiểm tra để xác nhận.",
}
LR_ACCURACY_LABEL = (
    "Độ chính xác khi trả lời mọi ca: ~74% (giữ riêng loại lỗi) / "
    "~83% (giữ riêng hệ thống), development – kiểm định chéo."
)


@lru_cache(maxsize=1)
def exploration_records():
    import json

    path = PLAYBOOK.parents[1] / "experiments/logrca-prompt-g2-20261210/G3_EXPLORATION.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def snapshot_digest(snapshot):
    import hashlib
    import json

    def normalize(value):
        if isinstance(value, list):
            return [normalize(x) for x in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    fields = ("case", "edges", "root", "old_root", "max_z")
    canonical = json.dumps(
        {key: normalize(snapshot[key]) for key in fields},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def classify_family(analysis, snapshot):
    """Show an archived LR comparison only for the identical development snapshot."""
    from logrca.prompt_g import FAMILY_LABEL, playbook

    if analysis.get("method") != "p1":
        return None
    row = exploration_records().get(analysis["case"])
    root = analysis["stages"]["root"]
    if not row or root.get("abstain", True) or root.get("root") != row["node"]:
        return None
    if snapshot_digest(snapshot) != row["snapshot_sha256"]:
        return None
    catalog = playbook()[row["family"]]
    family = row["family"]
    high = row["accepted"]
    checks = [dict(text=x, risk="low", source=f"playbook/{family}") for x in catalog["checks"]]
    actions = (
        [dict(catalog[key], source=f"playbook/{family}") for key in ("mitigation", "resolution")]
        if high
        else []
    )
    actions.sort(key=lambda action: {"low": 0, "medium": 1, "high": 2}[action["risk"]])
    return dict(
        label=LR_ACCURACY_LABEL,
        family=FAMILY_LABEL[family],
        confidence=row["confidence"],
        above_threshold=high,
        certainty=FAMILY_CERTAINTY[high],
        checks=checks,
        actions=actions,
        provenance=row["provenance"],
    )
