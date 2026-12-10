import numpy as np

from run_prompt_b import alignment, design_rows, p1_data, p1_fit


def test_only_gat_channel_is_replaced_in_dense_controls():
    row={'GATv2_FULL':np.array([2.,1.]),'GATv2_no_edge':np.array([0.,3.]),
         'GATv2_shuffled':np.array([1.,2.]),'MLP':np.array([3.,2.]),
         'RF_full':np.array([5.,6.])}
    real=design_rows({'x':row},['x'],'real')[0]
    zero=design_rows({'x':row},['x'],'no_edge')[0]
    assert np.array_equal(real[:,1:],zero[:,1:])
    assert np.array_equal(design_rows({'x':row},['x'],'no_gat')[0],real[:,1:])


def test_impact_includes_max_z_and_fault_uses_fit_only_scale():
    impact={'a':{'MLP':np.array([[1.,2.],[2.,3.]]),
                 'RF_diagnostic':np.array([[1.,2.],[0.,1.]]),'max_z':np.array([5.,0.])}}
    x,_,names=p1_data('impact','rcaeval',impact,impact,['a'],['a'],'no_gat')
    assert x[0].shape==(2,2,3) and names[-1]=='max_z'
    fit={'a':{'MLP':np.asarray(0.)},'b':{'MLP':np.asarray(2.)}}
    v={'c':{'MLP':np.asarray(5.)}}
    a,b,_=p1_data('fault','rcaeval',fit,v,['a','b'],['c'],'no_gat')
    assert np.allclose(a.ravel(),[-1,1]) and b[0,0]==4.


def test_p1_role_multiclass_and_cross_head_alignment():
    x=[np.array([[[3.,1.],[0.,1.]],[[0.,1.],[3.,1.]]])]
    w=p1_fit('role',x,[np.array([0,1])])
    assert w[0]>0 and w[1]>=0
    doc=dict(snapshot='early',dataset='rcaeval',axis='system',outer='TT',seed=1305,
             fit=['a','b'],val=['c'],keys=['c'],node_ids={'c':['x','y']},
             oof=[dict(train=['a'],predict=['b'],keys=['b'])])
    assert alignment(doc,doc)
    assert not alignment(doc,{**doc,'node_ids':{'c':['y','x']}})
