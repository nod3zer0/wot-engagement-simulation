"""Tests for network analysis helpers."""

import networkx as nx
import pytest

from wot_simulation.analysis import build_trust_graph, detect_communities, find_bridge_nodes
from wot_simulation.analysis.network_metrics import compute_network_metrics
from wot_simulation.models import AgentType, AlgorithmType, TrustNetworkModel


@pytest.fixture
def wot_model() -> TrustNetworkModel:
    model = TrustNetworkModel(num_users=40, algorithm=AlgorithmType.WOT, seed=7)
    for _ in range(10):
        model.step()
    return model


def test_build_trust_graph_matches_agents(wot_model: TrustNetworkModel) -> None:
    graph = build_trust_graph(wot_model)
    assert graph.number_of_nodes() == len(wot_model.agents_by_id)
    assert graph.number_of_edges() > 0
    # Every trust relation recorded on an agent appears as an edge.
    for agent in wot_model.agents_by_id.values():
        for target in agent.direct_trust:
            if target in wot_model.agents_by_id:
                assert graph.has_edge(agent.unique_id, target)


def test_belief_communities_cover_all_nodes(wot_model: TrustNetworkModel) -> None:
    graph = build_trust_graph(wot_model)
    communities = detect_communities(graph, method="belief")
    assert set(communities) == set(graph.nodes())
    # Cluster ids come from category * 2 + side, so at most 20 clusters.
    assert max(communities.values()) < 20


def test_structural_communities_partition(wot_model: TrustNetworkModel) -> None:
    graph = build_trust_graph(wot_model)
    communities = detect_communities(graph, method="structural")
    assert set(communities) == set(graph.nodes())


def test_bridge_nodes_require_cross_community_neighbors(wot_model: TrustNetworkModel) -> None:
    graph = build_trust_graph(wot_model)
    communities = detect_communities(graph, method="belief")
    bridges = find_bridge_nodes(graph, communities, method="threshold", threshold=2)
    for node in bridges:
        neighbor_comms = {communities.get(n) for n in nx.all_neighbors(graph, node)}
        assert len(neighbor_comms - {communities[node]}) >= 2


def test_network_metrics_keys(wot_model: TrustNetworkModel) -> None:
    graph = build_trust_graph(wot_model)
    communities = detect_communities(graph, method="belief")
    metrics = compute_network_metrics(graph, communities)
    for key in ("num_nodes", "num_edges", "avg_clustering", "power_law_exponent", "modularity"):
        assert key in metrics
    assert metrics["num_nodes"] == graph.number_of_nodes()
    assert metrics["power_law_exponent"] >= 0


def test_bots_present_in_small_population() -> None:
    model = TrustNetworkModel(num_users=40, algorithm=AlgorithmType.WOT, seed=7)
    bots = [a for a in model.agents_by_id.values() if a.agent_type == AgentType.BOT]
    assert len(bots) >= 1  # 40 * 0.02 = 0.8 -> int() floors to 0, remainder rule gives 1
