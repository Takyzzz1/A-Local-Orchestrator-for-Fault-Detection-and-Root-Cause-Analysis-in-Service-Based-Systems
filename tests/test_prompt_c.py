import numpy as np

from run_prompt_c import coverage, ece, frozen_logits, temperature, threshold, units


def test_threshold_preserves_equal_confidence_ties_and_abstains():
    rows={'a':(.9,True),'b':(.8,True),'c':(.8,False)}
    assert threshold(rows.values())==.9
    assert coverage(rows,.9)['coverage']==1/3
    assert threshold([(.9,False),(.4,False)]) is None


def test_temperature_and_case_grouping():
    logits=[20,-20,20,-20]
    y=[1,0,0,0]
    t=temperature('fault',logits,y)
    assert t>1
    keys=[('a',0),('a',1),('b',0),('b',1)]
    cases,p,h=units('fault',keys,logits,y,t)
    assert cases['a'][1] and not cases['b'][1]
    assert ece(p,h)<ece(*units('fault',keys,logits,y,1.)[1:])


def test_root_bundle_uses_candidate_local_z_and_locked_source_order():
    config={'weights':{'MLP':.7,'RF_full':.2}}
    raw={'c':{'MLP':np.array([3.,5.]),'RF_full':np.array([9.,8.])}}
    assert np.allclose(frozen_logits('root',config,raw,['c'])[0],[-.5,.5])
