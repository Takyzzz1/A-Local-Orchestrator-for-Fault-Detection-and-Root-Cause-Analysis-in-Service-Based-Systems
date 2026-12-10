from scripts.audit_graph_depth_need import distance, graph_stats, legacy_lengths


def test_hops_and_finite_diameter():
    nodes = [0, 1, 2, 3]
    edges = [(0, 1), (1, 2)]
    assert distance(nodes, edges, 2) == {2: 0}
    assert distance(nodes, edges, 2, undirected=True) == {2: 0, 1: 1, 0: 2}
    assert graph_stats(nodes, edges) == dict(nodes=4, edges=2, sinks=2,
                                              diameter_directed=2, diameter_undirected=2)


def test_legacy_walk_stops_at_sink():
    assert legacy_lengths([(0, 1)], 2, .5, 2., 1305) == [1] * 48 + [0] * 48
