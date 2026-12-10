from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cryptography.fernet import Fernet

import prepare_rcaeval_phase1 as prep
import score_rcaeval_phase1 as scorer


def test_both_span_ends_strictly_precede_cutoff_and_join_same_trace(tmp_path):
    path = tmp_path / "spans.parquet"
    pq.write_table(pa.table({
        "traceID": ["a", "a", "b", "a", "c", "c"],
        "spanID": ["p", "c", "c", "late", "p", "c"],
        "parentSpanID": [None, "p", "p", "p", None, "p"],
        "serviceName": ["front", "cart", "foreign", "after", "late-parent", "child"],
        "startTime": [100, 120, 125, 999990, 999990, 130],
        "duration": [10, 10, 10, 10, 11, 10],
    }), path)
    edges, _, last = prep.edges_before(path, 1)
    assert edges == [("front", "cart", 1, 130)]
    assert last < 1_000_000


def test_late_metrics_change_targets_without_changing_pre_features(tmp_path):
    path = tmp_path / "metrics.parquet"
    times = list(range(60, 520))
    column = "frontendservice_container-memory-cache"
    a = [10.0 if i < 360 else 20.0 for i in times]
    pq.write_table(pa.table({"time": times, column: a}), path)
    names, early, normal, late, audit = prep.metric_windows(path, "OB", 300)
    pq.write_table(pa.table({"time": times, column:[10.0 for _ in times]}), path)
    assert prep.metric_windows(path,"OB",300)[1:3] == (early, normal)
    assert ("frontendservice","frontend","metric") in names
    assert prep.metric_windows(path,"OB",300)[3]["frontend"] == [0.0]*4
    assert late["frontend"] == [30.0]*4
    assert audit["early"]["last"] == -1


@pytest.mark.parametrize("documented_taxonomy", [False, True])
def test_one_open_for_multiple_frozen_variants_and_tamper_preflight(tmp_path, monkeypatch, documented_taxonomy):
    monkeypatch.setattr(scorer,"check_resources",lambda _: (4*1024**3,4*1024**3))
    for name in ("inputs","sealed-targets"):
        (tmp_path/name).mkdir()
    spec=tmp_path/"SPEC.json"
    registration={"scorer_sha256":prep.digest(Path(scorer.__file__))}
    if documented_taxonomy:
        registration["gnn0_taxonomy"]={"L1":["data"],"L2":{"data":["data-mongodb"]}}
    prep.write_json(spec,registration)
    (tmp_path/"SPEC.sha256").write_text(prep.digest(spec))
    (tmp_path/"FOLDS.csv").write_text("axis,family,case,partition\nsystem,SS,c,holdout\n")
    prep.write_json(tmp_path/"inputs/c.json",{"case":"c","nodes":[{"id":"n"}]})
    key=Fernet.generate_key()
    (tmp_path/"scorer-key").write_bytes(key)
    (tmp_path/"sealed-targets/c.bin").write_bytes(Fernet(key).encrypt(
        b'{"gnn0":{"n":{"architecture":"datastore","function":"test"}},"gnn1":[0,1],"gnn2":"n","gnn_p":{}}'))
    files=["SPEC.json","FOLDS.csv","inputs/c.json","sealed-targets/c.bin"]
    if documented_taxonomy:
        (tmp_path/"gnn0-targets").mkdir()
        (tmp_path/"gnn0-targets/c.bin").write_bytes(Fernet(key).encrypt(b'{"n":{"L1":"data","L2":"data-mongodb"}}'))
        files.append("gnn0-targets/c.bin")
    seal=tmp_path/"SEAL.json"
    prep.write_json(seal,{name:prep.digest(tmp_path/name) for name in files})
    (tmp_path/"SEAL.sha256").write_text(prep.digest(seal))
    pred=tmp_path/"predictions.json"
    sample={"c":{"gnn0":{"n":["datastore","test"]},"gnn1":[0.1,0.9],"gnn2":["n"],"gnn_p":{"n":[0.1,None]}}}
    if documented_taxonomy:
        sample["c"]["gnn0"]["n"]=["data","data-mongodb"]
    prep.write_json(pred,{"P0-1305":sample,"P2-1305":sample})
    lock=tmp_path/"lock.json"
    config=tmp_path/"configuration.json"
    config.write_text("{}")
    prep.write_json(lock,{"axis":"system","family":"SS","seal_sha256":prep.digest(seal),
                         "predictions_sha256":prep.digest(pred),"artifacts":{"configuration.json":prep.digest(config)},
                         "fault_thresholds":{"P0-1305":0.5,"P2-1305":0.5}})
    saved=pred.read_bytes()
    pred.write_text("{}")
    with pytest.raises(ValueError,match="Prediction freeze"):
        scorer.score_fold(tmp_path,"system","SS",pred,lock)
    assert not (tmp_path/"holdout-evaluation").exists()
    pred.write_bytes(saved)
    scorer.score_fold(tmp_path,"system","SS",pred,lock)
    result=scorer.read_json(tmp_path/"holdout-evaluation/system-SS/SCORES.json")
    assert result["P0-1305"]["AUC"] == 1
    assert result["P2-1305"]["FAR"] == 0
    if documented_taxonomy:
        report=result["P0-1305"]["GNN0"]
        assert report["L1"]["classes"]["data"]["low_support"]
        assert report["L2"]["classes"]["data-mongodb"]["n"] == 1
        assert report["L2_given_L1"]["accuracy"] == 1
    with pytest.raises(FileExistsError):
        scorer.score_fold(tmp_path,"system","SS",pred,lock)


def test_class_reports_preserve_small_classes_and_separate_supported_macro():
    report=scorer.classification_report([("data","data")]*5+[("security","data")])
    assert report["classes"]["security"] == {"n":1,"correct":0,"f1":0.0,"low_support":True}
    assert not report["classes"]["data"]["low_support"]
    assert report["supported_macro_f1"] > report["macro_f1"]


def test_gnn1_views_are_anonymous_and_targets_follow_slot_shuffle(tmp_path, monkeypatch):
    import json
    import finalize_rcaeval_phase1 as blind

    monkeypatch.setattr(blind, "check_resources", lambda _: (4*1024**3,4*1024**3))
    base=tmp_path/"base"
    ready=tmp_path/"ready"
    for name in ("inputs","sealed-targets"):
        (base/name).mkdir(parents=True)
    prep.write_json(base/"SPEC.json",{})
    prep.write_json(base/"inputs/x.json",{
        "case":"x","nodes":[{"id":"n","normal":[11.0],"early":[22.0]}],"edges":[]})
    key=Fernet.generate_key()
    (base/"scorer-key").write_bytes(key)
    (base/"sealed-targets/x.bin").write_bytes(Fernet(key).encrypt(b'{"gnn1":[0,1]}'))
    for name in ("ALIASES.csv","ROLES.csv","GRAPH_STATS.csv","CUTOFF_EDGES.csv","CUTOFF_AUDIT.csv",
                 "FOLDS.csv","SUMMARY.json","CHANGES.md"):
        (base/name).write_text("")
    prep.write_json(base/"SEAL.json",{name:prep.digest(base/name)
                                    for name in ("SPEC.json","inputs/x.json","sealed-targets/x.bin")})
    (base/"SEAL.sha256").write_text(prep.digest(base/"SEAL.json"))
    blind.finalize(base,ready)
    node=blind.read(ready/"gnn1-inputs/x.json")["nodes"][0]
    assert set(node)=={"id","values"}
    targets=json.loads(Fernet((ready/"scorer-key").read_bytes()).decrypt(
        (ready/"sealed-targets/x.bin").read_bytes()))
    assert targets["gnn1"] == [int(value==[22.0]) for value in node["values"]]
    assert "normal" not in blind.read(ready/"inputs/x.json")["nodes"][0]
