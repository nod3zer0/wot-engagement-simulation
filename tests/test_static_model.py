"""Test the static stochastic-block-model comparison utility."""

from wot_simulation.network_model import ModelConfig, P2PTrustNetworkModel


def test_static_model_summary() -> None:
    model = P2PTrustNetworkModel(ModelConfig(num_users=60, seed=3))
    summary = model.summary()
    assert summary["users"] == 60
    assert summary["trust_edges"] == summary["naive_edges"] > 0
    assert summary["avg_degree"] > 0
    assert 0.0 <= summary["avg_clustering"] <= 1.0


def test_trust_edges_carry_topic_weights() -> None:
    config = ModelConfig(num_users=40, seed=1, topics=("politics", "science", "health"))
    model = P2PTrustNetworkModel(config)
    for _, _, data in model.trust_graph.edges(data=True):
        assert set(data["trust"]) == {"politics", "science", "health"}
        assert 0.1 <= data["trust_mean"] <= 1.0


def test_naive_graph_preserves_edges_with_engagement_weight() -> None:
    model = P2PTrustNetworkModel(ModelConfig(num_users=40, seed=1))
    for _, _, data in model.naive_graph.edges(data=True):
        assert data["engagement_weight"] == 1.0
