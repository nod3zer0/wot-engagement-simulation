"""Advanced network analysis metrics using NetworkX."""

from typing import Dict, Any, TYPE_CHECKING
import networkx as nx
import numpy as np
from collections import Counter

if TYPE_CHECKING:
    from ..models import TrustNetworkModel


def compute_network_metrics(graph: nx.DiGraph, communities: Dict[int, int] = None) -> Dict[str, Any]:
    """
    Compute comprehensive network metrics for advanced network analysis.

    Returns dictionary with network topology, centrality, and community metrics.
    """
    metrics = {}

    # ===== BASIC NETWORK PROPERTIES =====
    metrics['num_nodes'] = graph.number_of_nodes()
    metrics['num_edges'] = graph.number_of_edges()
    metrics['density'] = nx.density(graph)

    # ===== DEGREE DISTRIBUTION =====
    degrees = dict(graph.degree())
    in_degrees = dict(graph.in_degree())
    out_degrees = dict(graph.out_degree())

    metrics['avg_degree'] = np.mean(list(degrees.values())) if degrees else 0
    metrics['avg_in_degree'] = np.mean(list(in_degrees.values())) if in_degrees else 0
    metrics['avg_out_degree'] = np.mean(list(out_degrees.values())) if out_degrees else 0
    metrics['max_degree'] = max(degrees.values()) if degrees else 0
    metrics['degree_std'] = np.std(list(degrees.values())) if degrees else 0

    # ===== CLUSTERING & SMALL-WORLD =====
    # Convert to undirected for clustering
    G_undirected = graph.to_undirected()

    try:
        metrics['avg_clustering'] = nx.average_clustering(G_undirected)
        metrics['transitivity'] = nx.transitivity(G_undirected)
    except:
        metrics['avg_clustering'] = 0.0
        metrics['transitivity'] = 0.0

    # Small-world coefficient (if graph is connected)
    try:
        # Check if weakly connected
        if nx.is_weakly_connected(graph):
            # Average shortest path (on largest component)
            metrics['avg_path_length'] = nx.average_shortest_path_length(G_undirected)

            # Small-world sigma: (C/C_random) / (L/L_random)
            # C_random ≈ avg_degree / num_nodes
            # L_random ≈ ln(num_nodes) / ln(avg_degree)
            n = metrics['num_nodes']
            k = metrics['avg_degree']
            if k > 0 and n > 1:
                C_random = k / n
                L_random = np.log(n) / np.log(k) if k > 1 else 1
                C = metrics['avg_clustering']
                L = metrics['avg_path_length']

                if L_random > 0 and C_random > 0:
                    metrics['small_world_sigma'] = (C / C_random) / (L / L_random)
                else:
                    metrics['small_world_sigma'] = 0.0
            else:
                metrics['small_world_sigma'] = 0.0
        else:
            # Not connected - use largest component
            largest_cc = max(nx.weakly_connected_components(graph), key=len)
            subgraph = graph.subgraph(largest_cc).to_undirected()
            if len(largest_cc) > 1:
                metrics['avg_path_length'] = nx.average_shortest_path_length(subgraph)
            else:
                metrics['avg_path_length'] = 0.0
            metrics['small_world_sigma'] = 0.0
    except:
        metrics['avg_path_length'] = 0.0
        metrics['small_world_sigma'] = 0.0

    # ===== ASSORTATIVITY =====
    try:
        # Degree assortativity (do high-degree nodes connect to high-degree nodes?)
        metrics['degree_assortativity'] = nx.degree_assortativity_coefficient(graph)
    except:
        metrics['degree_assortativity'] = 0.0

    # ===== RECIPROCITY =====
    try:
        metrics['reciprocity'] = nx.reciprocity(graph)
    except:
        metrics['reciprocity'] = 0.0

    # ===== CENTRALITY MEASURES =====
    # Degree centrality
    degree_centrality = nx.degree_centrality(graph)
    metrics['max_degree_centrality'] = max(degree_centrality.values()) if degree_centrality else 0
    metrics['avg_degree_centrality'] = np.mean(list(degree_centrality.values())) if degree_centrality else 0

    # Betweenness centrality (computationally expensive - sample if large)
    if metrics['num_nodes'] < 500:
        betweenness = nx.betweenness_centrality(graph)
        metrics['max_betweenness'] = max(betweenness.values()) if betweenness else 0
        metrics['avg_betweenness'] = np.mean(list(betweenness.values())) if betweenness else 0
    else:
        # Sample for large graphs
        sample_size = min(100, metrics['num_nodes'])
        betweenness = nx.betweenness_centrality(graph, k=sample_size)
        metrics['max_betweenness'] = max(betweenness.values()) if betweenness else 0
        metrics['avg_betweenness'] = np.mean(list(betweenness.values())) if betweenness else 0

    # PageRank
    try:
        pagerank = nx.pagerank(graph, max_iter=100)
        metrics['max_pagerank'] = max(pagerank.values()) if pagerank else 0
        metrics['avg_pagerank'] = np.mean(list(pagerank.values())) if pagerank else 0
    except:
        metrics['max_pagerank'] = 0.0
        metrics['avg_pagerank'] = 0.0

    # ===== COMMUNITY STRUCTURE =====
    if communities:
        # Modularity
        community_list = []
        for comm_id in set(communities.values()):
            community_list.append([node for node, c in communities.items() if c == comm_id])

        try:
            metrics['modularity'] = nx.community.modularity(G_undirected, community_list)
        except:
            metrics['modularity'] = 0.0

        metrics['num_communities'] = len(set(communities.values()))

        # Community sizes
        comm_sizes = Counter(communities.values())
        metrics['avg_community_size'] = np.mean(list(comm_sizes.values()))
        metrics['max_community_size'] = max(comm_sizes.values())
        metrics['min_community_size'] = min(comm_sizes.values())

        # Inter-community vs intra-community edges
        intra_edges = 0
        inter_edges = 0
        for u, v in graph.edges():
            if communities.get(u) == communities.get(v):
                intra_edges += 1
            else:
                inter_edges += 1

        total_edges = intra_edges + inter_edges
        metrics['intra_community_edges'] = intra_edges
        metrics['inter_community_edges'] = inter_edges
        metrics['inter_community_ratio'] = inter_edges / total_edges if total_edges > 0 else 0

    # ===== CONNECTIVITY =====
    metrics['num_weakly_connected_components'] = nx.number_weakly_connected_components(graph)
    metrics['num_strongly_connected_components'] = nx.number_strongly_connected_components(graph)

    # Largest component size
    largest_wcc = max(nx.weakly_connected_components(graph), key=len)
    metrics['largest_component_size'] = len(largest_wcc)
    metrics['largest_component_fraction'] = len(largest_wcc) / metrics['num_nodes'] if metrics['num_nodes'] > 0 else 0

    # ===== SCALE-FREE ANALYSIS =====
    # Fit power-law to degree distribution
    degree_sequence = sorted([d for n, d in graph.degree()], reverse=True)
    if len(degree_sequence) > 0:
        # Simple power-law exponent estimate (more sophisticated methods exist)
        # Using cumulative degree distribution
        degree_counts = Counter(degree_sequence)
        degrees = sorted(degree_counts.keys())

        if len(degrees) > 3 and max(degrees) > 1:
            # Log-log regression for power-law exponent
            x = np.log(degrees[1:])  # Skip degree 0
            y = np.log([sum(1 for d in degree_sequence if d >= deg) for deg in degrees[1:]])

            if len(x) > 1 and len(y) > 1:
                # Linear regression
                coeffs = np.polyfit(x, y, 1)
                metrics['power_law_exponent'] = -coeffs[0]  # Negative of slope
            else:
                metrics['power_law_exponent'] = 0.0
        else:
            metrics['power_law_exponent'] = 0.0
    else:
        metrics['power_law_exponent'] = 0.0

    return metrics


def analyze_trust_properties(graph: nx.DiGraph) -> Dict[str, float]:
    """
    Analyze trust-specific properties of the network.

    Assumes edges have 'trust_mean' attribute.
    """
    metrics = {}

    # Trust edge weights
    trust_values = []
    for u, v, data in graph.edges(data=True):
        trust = data.get('trust_mean', 0.5)
        trust_values.append(trust)

    if trust_values:
        metrics['avg_trust'] = np.mean(trust_values)
        metrics['median_trust'] = np.median(trust_values)
        metrics['std_trust'] = np.std(trust_values)
        metrics['min_trust'] = np.min(trust_values)
        metrics['max_trust'] = np.max(trust_values)

        # High trust edges (>0.7)
        high_trust = sum(1 for t in trust_values if t > 0.7)
        low_trust = sum(1 for t in trust_values if t < 0.3)
        metrics['high_trust_edges_ratio'] = high_trust / len(trust_values)
        metrics['low_trust_edges_ratio'] = low_trust / len(trust_values)
    else:
        metrics['avg_trust'] = 0.0
        metrics['median_trust'] = 0.0
        metrics['std_trust'] = 0.0
        metrics['min_trust'] = 0.0
        metrics['max_trust'] = 0.0
        metrics['high_trust_edges_ratio'] = 0.0
        metrics['low_trust_edges_ratio'] = 0.0

    return metrics


def compute_centrality_rankings(graph: nx.DiGraph, top_k: int = 10) -> Dict[str, list]:
    """
    Compute top-K nodes by various centrality measures.

    Returns dict with lists of (node_id, centrality_value) tuples.
    """
    rankings = {}

    # Degree centrality
    degree_cent = nx.degree_centrality(graph)
    rankings['degree'] = sorted(degree_cent.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # In-degree centrality
    in_degree_cent = nx.in_degree_centrality(graph)
    rankings['in_degree'] = sorted(in_degree_cent.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Out-degree centrality
    out_degree_cent = nx.out_degree_centrality(graph)
    rankings['out_degree'] = sorted(out_degree_cent.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Betweenness centrality
    if graph.number_of_nodes() < 500:
        betweenness = nx.betweenness_centrality(graph)
    else:
        betweenness = nx.betweenness_centrality(graph, k=100)
    rankings['betweenness'] = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # PageRank
    try:
        pagerank = nx.pagerank(graph, max_iter=100)
        rankings['pagerank'] = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:top_k]
    except:
        rankings['pagerank'] = []

    return rankings
