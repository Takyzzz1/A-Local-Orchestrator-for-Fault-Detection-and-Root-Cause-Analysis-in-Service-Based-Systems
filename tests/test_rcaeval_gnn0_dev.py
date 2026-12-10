import pytest

from gnn0_rcaeval_dev import classify, labeled_ids, load_graph, scores


def test_unknown_has_no_training_index_or_metric_denominator():
    assert labeled_ids([("unknown","unknown"),("data","data-mongodb"),("business","unknown")]) == [1]
    report=scores([("a","unknown","data"),("b","data","unknown"),("c","data","data")],1305,20)
    assert report["n"] == 2 and report["accuracy"] == .5


def test_many_case_appearances_do_not_multiply_service_support():
    report=scores([("a","data","data")]*245+[("b","business","data")],1305,20)
    assert report["n"] == 2 and report["accuracy"] == .5
    assert report["classes"]["data"] == {"n":1,"under_5":True}


def test_outer_system_is_rejected_before_accessing_data(tmp_path):
    with pytest.raises(ValueError,match="outer held system"):
        load_graph(tmp_path,{},"OB",("TT","SS"),[],{},{},b"x")


def test_evidenced_alias_and_other_system_identity_have_different_actions():
    row={"system":"OB","L1":"unknown","source_url":"","evidence_note":""}
    assert classify({**row,"service":"frontend-external"})[:2] == ("alias","frontend")
    assert classify({**row,"service":"front-end"})[:2] == ("non-application",None)
