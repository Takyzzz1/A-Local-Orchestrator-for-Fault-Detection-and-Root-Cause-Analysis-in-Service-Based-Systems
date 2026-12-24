import copy

import pytest
import torch
from torch_geometric.data import Batch, Data

from train_base_models import GAT_VARIANTS, NodeMLP, validate_oof


def test_mlp_does_not_use_edges_or_virtual_nodes():
    torch.manual_seed(1305)
    model=NodeMLP(8,'root',1).eval()
    x=torch.randn(5,8)
    real=Batch.from_data_list([Data(x=x,edge_index=torch.tensor([[0,1,2],[1,2,3]]))])
    empty=Batch.from_data_list([Data(x=x,edge_index=torch.empty((2,0),dtype=torch.long))])
    shuffled=Batch.from_data_list([Data(x=x,edge_index=torch.tensor([[0,1,2],[2,3,1]]))])
    assert model(real).shape==(5,)
    assert torch.equal(model(real),model(empty)) and torch.equal(model(real),model(shuffled))


def test_oof_mask_and_identity_contract(monkeypatch):
    catalog={'a':['0'],'b':['1'],'v':['2']}
    monkeypatch.setattr('train_base_models.gat.node_ids',lambda *a:catalog)
    monkeypatch.setattr('train_base_models.gat.groups',lambda task,dataset,ids:ids)
    monkeypatch.setattr('train_base_models.report.truth',lambda task,dataset,ids:(ids,[0]*len(ids)))
    monkeypatch.setattr('train_base_models.expected_scope',lambda doc:(['a','b'],['v']))
    blocks=[dict(train=[x],predict=[y],keys=[y],
                 logits={m:[[.2]] for m in GAT_VARIANTS.values()}) for x,y in [('a','b'),('b','a')]]
    input=dict(task='root',dataset='rcaeval',fit=['a','b'],val=['v'],keys=['v'],node_ids=catalog,oof=blocks)
    validate_oof(input)
    bad=copy.deepcopy(input)
    del bad['oof'][0]['logits']['shuffled']
    with pytest.raises(ValueError,match='edge mask'):
        validate_oof(bad)
    bad=copy.deepcopy(input)
    bad['oof'][0]['train']=['a','b']
    with pytest.raises(ValueError,match='group-held'):
        validate_oof(bad)
