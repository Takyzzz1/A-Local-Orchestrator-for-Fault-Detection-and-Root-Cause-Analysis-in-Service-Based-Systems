import numpy as np
import pytest
from scipy.optimize import check_grad

from fusion_logits_v2 import fit_weights, p1_objective, risk_cut, risk_report, verify_oof


def test_p1_gradients_and_nonnegative_coefficients():
    for task,y in [('root',[1,0]),('impact',[np.array([[0],[1]]),np.array([[1]])])]:
        x=[np.array([[0.,1.],[2.,0.]]),np.array([[1.,0.]])]
        if task=='impact':
            x=[a[:,None,:] for a in x]
        objective=p1_objective(x,y,task)
        assert check_grad(lambda w:objective(w)[0],lambda w:objective(w)[1],np.ones(2))<1e-5
        assert fit_weights(x,y,task)[0]>0


def test_risk_uses_tie_complete_thresholds():
    c,y=[.9,.8,.8,.7],[1,1,0,0]
    assert risk_cut(c,y)==.9
    assert risk_report(c,y,.9)['coverage']==.25
    assert risk_cut(c,[0,0,0,0]) is None


def test_oof_rejects_training_overlap(monkeypatch):
    monkeypatch.setattr('fusion_logits_v2.run.groups',lambda task,ds,ids:ids)
    example=dict(task='root',dataset='rcaeval',fit=['a','b'],val=['c'],
                 oof=[dict(train=['a','b'],predict=['b'])])
    with pytest.raises(ValueError,match='not group-held'):
        verify_oof(example)
