"""Read-only investigation recommendations for the frozen Workbench."""

import json
from functools import lru_cache
from pathlib import Path

import yaml

PLAYBOOK = Path(__file__).resolve().parents[2] / "configs/playbook_vi.yaml"
RISK = {"low": 0, "medium": 1, "high": 2}
FAMILY_LABEL = dict(
    cpu="CPU",
    memory="Bộ nhớ",
    disk="Đĩa",
    delay="Độ trễ",
    connection="Kết nối",
    application="Ứng dụng",
)


@lru_cache(maxsize=1)
def playbook():
    return yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8-sig"))


def recommend(analysis, diagnosis=None):
    catalog = playbook()
    stages, names = analysis["stages"], analysis["names"]
    t2 = stages["root"]
    root = t2.get("root") if not t2.get("abstain", True) else None
    diagnosis = diagnosis or {}
    family = diagnosis.get("family") if root is not None and diagnosis.get("accepted") else None
    if family not in FAMILY_LABEL:
        family = None
    confidence = diagnosis.get("confidence") if family else None
    level = (
        "cao"
        if family and min(t2["confidence"], confidence) >= 0.85
        else ("trung bình" if family else "từ chối phân loại")
    )
    title = "T2 chưa xác định được dịch vụ gốc."
    if root is not None:
        title = f"T2 nghi dịch vụ {names[root]}, tin cậy {t2['confidence']:.0%}."
    if family:
        title += f" T4a nghi họ {FAMILY_LABEL[family]}, tin cậy {confidence:.0%}."
    evidence = [{"source": "T2", "text": title}]
    if root is not None:
        for row in stages["role"].get("rows", []):
            if row["node"] == root and row.get("label"):
                evidence.append({"source": "T0", "text": f"Vai trò: {row['label']}."})
        for path in analysis.get("paths", [])[:3]:
            evidence.append({"source": "DKG", "text": " → ".join(names[node] for node in path)})
        for metric in diagnosis.get("evidence", [])[:3]:
            evidence.append({"source": "T4a", "text": metric})
    selected = catalog[family or "abstain"]
    checks = [
        {"source": f"playbook/{family or 'abstain'}", "text": text} for text in selected["checks"]
    ]
    if root is not None and family is None:
        checks.insert(
            0,
            {
                "source": "T2",
                "text": f"Kiểm tra telemetry của {names[root]} và đối chiếu với đường cơ sở.",
            },
        )
    actions = [
        {"source": f"playbook/{family}", "reference": catalog["sources"][family], **selected[k]}
        for k in ("mitigation", "resolution")
        if k in selected
    ]
    actions.sort(key=lambda action: RISK[action["risk"]])
    affected = [
        row
        for row in stages["impact"].get("rows", [])
        if row.get("affected") and not row.get("abstain")
    ]
    affected.sort(key=lambda row: -row.get("confidence", 0))
    watch = [
        {"source": "TP", "service": names[row["node"]], "horizon": row["horizon"]}
        for row in affected[:8]
    ]
    return dict(
        conclusion=title,
        evidence=evidence,
        checks=checks,
        actions=actions,
        watch=watch,
        certainty=level,
        note=catalog["safety"],
    )


def allowed_sentences(recommendation):
    return [
        recommendation["conclusion"],
        *(
            item["text"]
            for section in ("evidence", "checks", "actions")
            for item in recommendation[section]
        ),
        *(f"{row['service']}: {row['horizon']}" for row in recommendation["watch"]),
        recommendation["note"],
    ]


def validate_narration(output, recommendation):
    """Accept only exact sentences grounded in the recommendation."""
    items = (
        output.get("sentences")
        if isinstance(output, dict) and set(output) == {"sentences"}
        else None
    )
    allowed = set(allowed_sentences(recommendation))
    return bool(
        isinstance(items, list)
        and items
        and all(isinstance(i, str) and i in allowed for i in items)
    )


def narrate(recommendation, generate):
    schema = {
        "type": "object",
        "properties": {"sentences": {"type": "array", "items": {"type": "string"}}},
        "required": ["sentences"],
        "additionalProperties": False,
    }
    fixed = " ".join(dict.fromkeys(allowed_sentences(recommendation)))
    try:
        response = generate(
            "t4_sentences",
            schema,
            "Dùng duy nhất các câu có nguyên văn trong JSON. Sắp xếp thành đoạn ngắn. "
            "Không thêm dịch vụ, số liệu hay hành động.",
            json.dumps(recommendation, ensure_ascii=False, separators=(",", ":")),
            max_tokens=384,
        )
    except json.JSONDecodeError:
        return {"text": fixed, "mode": "fixed", "status": "violation"}
    except (RuntimeError, OSError, ValueError, KeyError):
        return {"text": fixed, "mode": "fixed", "status": "runtime_error"}
    if not validate_narration(response, recommendation):
        return {"text": fixed, "mode": "fixed", "status": "violation"}
    return {"text": " ".join(response["sentences"]), "mode": "qwen", "status": "valid"}


def recommend_snapshot(analysis, snapshot):
    """Use the frozen root's early telemetry as evidence, without releasing a family."""
    from math import expm1, isfinite
    from numbers import Real

    t2 = analysis["stages"]["root"]
    node = t2.get("root")
    evidence = []
    if node is not None and not t2.get("abstain", True):
        features = snapshot.get("root", [])[node]
        observed = features[7:14]
        channels = ("lưu lượng", "lỗi ứng dụng", "độ trễ", "CPU", "bộ nhớ", "đĩa", "mạng")
        values = [
            (float(z), name)
            for z, flag, name in zip(features[:7], observed, channels, strict=True)
            if flag == 1 and isinstance(z, Real) and isfinite(z) and 0 < z < 50
        ]
        evidence = [
            f"{name}: robust z = {expm1(z):.2f}." for z, name in sorted(values, reverse=True)[:3]
        ]
    return recommend(analysis, {"evidence": evidence})
