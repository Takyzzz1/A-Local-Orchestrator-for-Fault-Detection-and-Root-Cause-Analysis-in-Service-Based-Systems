import numpy as np

from scripts.rw_features import contexts, ppr, rwpe, walks


def test_sink_restart_is_not_a_graph_transition():
    result = list(walks(2, [(0,1)], 4, 1, 1305, bidirectional=False))
    assert result[0] == ([0,1,0,1,0], ["call","restart","call","restart"])
    assert result[1][1] == ["restart"]*4
    assert list(walks(2, [(0,1)], 4, 1, 1305))[1][1][:2] == ["called_by","call"]


def test_rwpe_and_ppr():
    values=rwpe(3,[(0,1)],steps=2)
    np.testing.assert_array_equal(values,[[0,0,0,1],[0,0,0,1],[0,0,0,0]])
    p=ppr(3,[(0,1)],.9)
    np.testing.assert_allclose(p.sum(axis=1),1)
    np.testing.assert_array_equal(p[2],[0,0,1])
    np.testing.assert_allclose([p[0,1],p[1,0]],[.9/1.9]*2)


def test_context_shapes_and_legacy():
    x=contexts(3,[(0,1)],3,1305,bidirectional=False,restart=False)
    assert x.shape==(3,96)
    assert not x[2].any()
    y=contexts(3,[(0,1)],4,1305,z=[0,1,4])
    assert y.shape==(3,512)
    np.testing.assert_allclose(np.linalg.norm(y,axis=1),1)
