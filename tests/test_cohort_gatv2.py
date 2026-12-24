import pytest
import torch

from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame


@pytest.mark.parametrize("output_width", [26, 1])
def test_gatv2_observed_edges_change_predictions_and_backpropagate(output_width):
    torch.manual_seed(1305)
    model = GATv2SnapshotHead(2, output_width, GATv2Config(dropout=0))
    features = torch.tensor([[1.0, 3.0], [2.0, 0.0], [4.0, 5.0]])
    edges = torch.tensor([[0, 1], [1, 2]])
    targets = torch.tensor([1, 2])
    frames = (EntityFrame(features, edges, targets),) * 2
    graph = model(frames)
    control = model(frames, remove_edges=True)
    assert graph.shape == control.shape == (2, output_width)
    assert not torch.allclose(graph, control)
    graph.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="observed non-self relation"):
        model((EntityFrame(features, edges[:, :0], targets),))
