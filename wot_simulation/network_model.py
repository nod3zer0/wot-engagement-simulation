from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np


@dataclass(slots=True)
class ModelConfig:
    num_users: int = 120
    num_communities: int = 4
    intra_community_prob: float = 0.12
    inter_community_prob: float = 0.02
    topics: tuple[str, ...] = ("politics", "science", "health")
    seed: int = 42


@dataclass(slots=True)
class P2PTrustNetworkModel:
    config: ModelConfig
    trust_graph: nx.Graph = field(init=False)
    naive_graph: nx.Graph = field(init=False)

    def __post_init__(self) -> None:
        self.trust_graph = build_trust_network(self.config)
        self.naive_graph = build_naive_network(self.trust_graph)

    def summary(self) -> dict[str, Any]:
        trust = self.trust_graph
        naive = self.naive_graph
        return {
            "users": trust.number_of_nodes(),
            "trust_edges": trust.number_of_edges(),
            "naive_edges": naive.number_of_edges(),
            "avg_degree": float(np.mean([degree for _, degree in trust.degree()])),
            "num_connected_components": nx.number_connected_components(trust),
            "avg_clustering": nx.average_clustering(trust),
        }


def build_trust_network(config: ModelConfig) -> nx.Graph:
    rng = np.random.default_rng(config.seed)

    community_sizes = _split_sizes(config.num_users, config.num_communities)

    p_matrix = [[config.inter_community_prob] * config.num_communities for _ in range(config.num_communities)]
    for i in range(config.num_communities):
        p_matrix[i][i] = config.intra_community_prob

    graph = nx.stochastic_block_model(community_sizes, p_matrix, seed=config.seed)
    graph = nx.Graph(graph)

    _attach_user_attributes(graph, config, rng)
    _attach_trust_attributes(graph, config, rng)
    return graph


def build_naive_network(trust_graph: nx.Graph) -> nx.Graph:
    naive = nx.Graph()
    naive.add_nodes_from(trust_graph.nodes(data=True))
    naive.add_edges_from((u, v) for u, v in trust_graph.edges())

    for u, v in naive.edges():
        naive[u][v]["engagement_weight"] = 1.0

    return naive


def _split_sizes(total: int, buckets: int) -> list[int]:
    base = total // buckets
    remainder = total % buckets
    sizes = [base] * buckets
    for i in range(remainder):
        sizes[i] += 1
    return sizes


def _attach_user_attributes(graph: nx.Graph, config: ModelConfig, rng: np.random.Generator) -> None:
    for node, data in graph.nodes(data=True):
        community = int(data.get("block", 0))
        graph.nodes[node]["community"] = community
        graph.nodes[node]["activity_level"] = float(rng.uniform(0.2, 1.0))
        graph.nodes[node]["skepticism"] = float(rng.uniform(0.0, 1.0))
        graph.nodes[node]["name"] = f"user_{node}"


def _attach_trust_attributes(graph: nx.Graph, config: ModelConfig, rng: np.random.Generator) -> None:
    for u, v in graph.edges():
        topic_trust = {topic: float(rng.uniform(0.1, 1.0)) for topic in config.topics}
        graph[u][v]["trust"] = topic_trust
        graph[u][v]["trust_mean"] = float(np.mean(list(topic_trust.values())))
