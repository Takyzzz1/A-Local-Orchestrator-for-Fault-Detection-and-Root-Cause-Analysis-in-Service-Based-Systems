import torch
from torch_geometric.data import Batch, Data

from gatv2_shared_encoder import EncoderConfig, WholeNetwork, typed_graph


def test_typed_edges_and_virtual_nodes_are_graph_local():
    membership = torch.tensor([0, 0, 1, 1, 1])
    edges, kinds, count = typed_graph(torch.tensor([[0, 2], [1, 4]]), membership, True, True)
    assert count == 2
    typed = {(u, v, k) for (u, v), k in zip(edges.T.tolist(), kinds.argmax(1).tolist(), strict=True)}
    assert {(0, 1, 0), (1, 0, 1), (4, 6, 2), (6, 4, 3)} <= typed
    expanded = membership.tolist() + [0, 1]
    assert all(expanded[u] == expanded[v] for u, v, _ in typed)


def test_raw_logits_preserve_candidate_and_batch_sizes():
    batch = Batch.from_data_list([
        Data(x=torch.ones(2, 5), edge_index=torch.tensor([[0], [1]])),
        Data(x=torch.zeros(3, 5), edge_index=torch.empty((2, 0), dtype=torch.long)),
    ])
    head_sizes = {'root': 1, 'role': 7, 'fault': 1, 'impact': 3}
    for conf in (EncoderConfig(depth=6), EncoderConfig(jk=False, virtual=False, directed=False)):
        model = WholeNetwork(5, conf, head_sizes)
        for task, shape in {'root': (5,), 'role': (5, 7), 'fault': (2,), 'impact': (5, 3)}.items():
            logits = model(batch, task)
            assert logits.shape == shape and logits.isfinite().all()
            logits.sum().backward()
