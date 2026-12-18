"""Community detection and network analysis functions."""

from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    from ..models.simulation import TrustNetworkModel


def build_trust_graph(model: 'TrustNetworkModel') -> nx.DiGraph:
    """Build NetworkX graph for visualization with communities and bridges."""
    graph = nx.DiGraph()

    for agent_id, agent in model.agents_by_id.items():
        graph.add_node(agent_id,
                      agent_type=agent.agent_type.value,
                      name=f"{agent.agent_type.value}_{agent_id}",
                      belief=agent.political_position)

    for source_id, agent in model.agents_by_id.items():
        for target_id, trust_values in agent.direct_trust.items():
            trust_mean = float(np.mean(trust_values)) if trust_values else 0.5
            graph.add_edge(source_id, target_id, trust_mean=trust_mean)

    return graph


def detect_communities(graph: nx.DiGraph, method: str = "structural") -> dict[int, int]:
    """Detect communities using structural or political-position-based method.

    Args:
        graph: Network graph
        method: "structural" (Louvain on trust network) or "belief" (based on political position)
    """
    if method == "belief":
        # Political-position-based communities (echo chambers by political alignment)
        # Creates 20 clusters: 10 categories × 2 sides (left/right)
        node_to_community = {}
        for node in graph.nodes():
            if 'belief' in graph.nodes[node]:
                political_position = graph.nodes[node]['belief']
                # Find which category user is most extreme about
                dominant_category = int(np.argmax(np.abs(political_position)))
                # Are they left (-) or right (+) on that category?
                is_left = political_position[dominant_category] < 0
                # Cluster ID: category * 2 + side (0=left, 1=right)
                cluster_id = dominant_category * 2 + (0 if is_left else 1)
                node_to_community[node] = cluster_id
            else:
                node_to_community[node] = 0
        return node_to_community

    else:
        # Structural communities (Louvain on trust network)
        undirected = graph.to_undirected()

        try:
            import networkx.algorithms.community as nx_comm
            communities = nx_comm.louvain_communities(undirected, seed=42)

            # Map node -> community_id
            node_to_community = {}
            for comm_id, community in enumerate(communities):
                for node in community:
                    node_to_community[node] = comm_id
            return node_to_community
        except:
            # Fallback: use political position
            node_to_community = {}
            for node in graph.nodes():
                if 'belief' in graph.nodes[node]:
                    political_position = graph.nodes[node]['belief']
                    node_to_community[node] = int(np.argmax(np.abs(political_position)))
                else:
                    node_to_community[node] = 0
            return node_to_community


def find_bridge_nodes(graph: nx.DiGraph, communities: dict[int, int],
                      method: str = "betweenness", threshold: float = 0.1) -> set[int]:
    """Find bridge nodes that connect different communities.

    Args:
        graph: Network graph
        communities: Node -> community_id mapping
        method: "betweenness" (uses centrality), "threshold" (min cross-community links), or "hybrid"
        threshold: For betweenness, percentile threshold (0.1 = top 10%)
                  For threshold method, min number of cross-community links required
    """
    bridge_nodes = set()

    if method == "betweenness" or method == "hybrid":
        # Use betweenness centrality - measures how often node lies on shortest paths
        undirected = graph.to_undirected()
        betweenness = nx.betweenness_centrality(undirected)

        # Find top N% by betweenness that also bridge communities
        sorted_nodes = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
        top_n = max(1, int(len(sorted_nodes) * threshold))

        for node, centrality in sorted_nodes[:top_n]:
            my_community = communities.get(node, 0)
            neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
            neighbor_communities = {communities.get(n, 0) for n in neighbors}

            # Must connect at least 2 different communities
            if len(neighbor_communities) >= 2 and my_community in neighbor_communities:
                bridge_nodes.add(node)

    elif method == "threshold":
        # Threshold method: must connect to at least N different communities
        min_cross_links = int(threshold) if threshold >= 1 else 2

        for node in graph.nodes():
            my_community = communities.get(node, 0)
            neighbors = set(graph.successors(node)) | set(graph.predecessors(node))

            # Count connections to OTHER communities
            cross_community_neighbors = [
                n for n in neighbors
                if communities.get(n, 0) != my_community
            ]

            if len(cross_community_neighbors) >= min_cross_links:
                bridge_nodes.add(node)

    return bridge_nodes
