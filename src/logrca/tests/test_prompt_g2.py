from logrca.prompt_g2 import confidence_text, recommend_snapshot
from logrca.tests.test_prompt_g import sample


def test_answered_root_does_not_use_t2_abstention_playbook():
    data = sample()
    result = recommend_snapshot(data, {"root": [[0] * 14]})
    assert all(item["source"] != "playbook/abstain" for item in result["checks"])
    assert [item["risk"] for item in result["actions"]] == ["low", "low", "high"]
    assert not recommend_snapshot(sample(True), {})["actions"]


def test_t4_shows_t2_confidence_and_grouped_watch():
    data = sample()
    data["stages"]["root"]["confidence"] = 0.999
    data["stages"]["impact"]["rows"] = [
        dict(node=0, affected=True, horizon=2, confidence=0.97),
        dict(node=0, affected=True, horizon=1, confidence=0.91),
    ]
    result = recommend_snapshot(data, {"root": [[0] * 14]})
    assert "T2" in result["conclusion"] and "> 99%" in result["conclusion"]
    assert confidence_text(0.9122) == "91.2%"
    assert [(r["service"], r["horizon"], r["confidence"]) for r in result["watch"]] == [
        ("cart", 1, 0.97)
    ]


def test_family_diagnosis_label_and_high_confidence_actions(monkeypatch):
    from logrca import prompt_g2 as g2

    data = sample()
    data.update(case="locked-demo", method="p1")
    snapshot = dict(case="locked-demo", edges=[], root=[[0] * 14], old_root=[], max_z=[0])
    record = dict(
        node=0,
        family="cpu",
        confidence=0.95,
        accepted=True,
        provenance="fold fixture",
        snapshot_sha256=g2.snapshot_digest(snapshot),
    )
    monkeypatch.setattr(g2, "exploration_records", lambda: {"locked-demo": record})
    result = g2.classify_family(data, snapshot)
    assert "~74%" in result["label"] and "~83%" in result["label"]
    assert result["above_threshold"] and len(result["actions"]) == 2
    record["accepted"] = False
    lower = g2.classify_family(data, snapshot)
    assert lower["checks"] and not lower["actions"]
    assert g2.classify_family(data, dict(snapshot, max_z=[1])) is None
    data["stages"]["root"]["abstain"] = True
    assert g2.classify_family(data, snapshot) is None


def test_visible_recommendation_strings_are_descriptive():
    from pathlib import Path
    from logrca.prompt_g2 import LR_ACCURACY_LABEL

    ui = Path(__file__).resolve().parents[3] / "web/logrca-v3"
    text = (
        LR_ACCURACY_LABEL
        + " "
        + (ui / "frozen.html").read_text(encoding="utf8")
        + " "
        + (ui / "frozen.js").read_text(encoding="utf8")
    )
    for forbidden in ("gate", "qua cổng", "quy tắc phát hành", "chưa đạt"):
        assert forbidden not in text.lower()
