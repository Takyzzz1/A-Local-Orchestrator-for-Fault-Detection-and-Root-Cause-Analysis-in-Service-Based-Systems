from logrca.workbench_d4 import selfcheck, sample, folds
from logrca.workbench_telemetry import snapshot_from_telemetry


def test_default_demo_uses_held_out_result_and_edge_controls():
    d = sample()
    p = d["provenance"]
    fold = next(f for f in folds() if f["axis"] == p["axis"] and f["outer"] == p["fold"])
    assert d["case"] in fold["val"] and d["case"] not in fold["fit"]
    assert d["edges"] and not sample("P1", "removed")["edges"]
    assert sample("P1", "removed")["stages"]["root"]["confidence"] is None


def test_selfcheck_matches_published_rounding():
    data = selfcheck()
    assert data["unique"] == {"fault": 525, "root": 525}
    assert len(data["rows"]) == 84
    expected = {"fault_type": ("86.30%", "99.83%"), "system": ("88.31%", "99.55%")}
    assert {
        axis: tuple(f"{x:.2%}" for x in result) for axis, result in data["totals"]["root"].items()
    } == expected


def test_new_telemetry_excludes_late_metric_and_edges():
    from copy import deepcopy
    from pytest import raises

    doc = dict(
        case="new-qa",
        observation_start=0,
        metrics=[dict(service="cart", metric="cpu", time=t, value=2) for t in range(-180, 60, 15)],
    )
    read = snapshot_from_telemetry(doc)
    assert not read["edges"] and len(read["fault"]) == 2
    copy = deepcopy(doc)
    copy["metrics"].append(dict(service="cart", metric="cpu", time=60, value=1e9))
    assert snapshot_from_telemetry(copy) == read
    with raises(KeyError):
        snapshot_from_telemetry({"observation_start": 0})
