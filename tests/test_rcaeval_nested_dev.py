from pathlib import Path

import numpy as np
import pytest

from run_rcaeval_nested_dev import bfs, evaluate, load_case


def test_outer_case_denied_before_any_target_access(tmp_path):
    with pytest.raises(ValueError,match="outer holdout"):
        load_case(tmp_path,{},"sealed",{"dev"},None,"GNN2")


def test_gnn1_bootstrap_keeps_pairs_and_auc_counts_ties():
    rows=[("a",0),("a",1),("b",0),("b",1)]
    out=evaluate("GNN1",rows,[.1,.9,.5,.5],1305,.5)
    assert out["n"] == 2
    assert out["AUC"]["value"] == .875
    assert out["FAR"]["value"] == .5


def test_root_ranking_ties_have_uniform_order():
    result=evaluate("GNN2",[("sample",1)],[np.array([.5,.5])],1305,.5)
    assert result["Hit1"]["value"] == .5
    assert result["Hit3"]["value"] == 1
    assert result["MRR"]["value"] == .75


def test_bfs_does_not_treat_incoming_calls_as_reachable():
    assert bfs([(1,0),(1,2),(2,3)],4,0).tolist() == [0,5,5,5]
