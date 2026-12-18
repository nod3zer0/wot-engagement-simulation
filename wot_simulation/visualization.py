from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def draw_trust_network(
    graph: nx.Graph,
    topic: str | None = None,
    title: str = "Trust-based network",
    with_labels: bool = False,
    seed: int = 42,
    positions: dict | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    if positions is None:
        positions = nx.spring_layout(graph, seed=seed)
    communities = [graph.nodes[n].get("community", 0) for n in graph.nodes()]

    edge_weights = []
    for u, v, data in graph.edges(data=True):
        if topic and "trust" in data and topic in data["trust"]:
            edge_weights.append(data["trust"][topic])
        else:
            edge_weights.append(data.get("trust_mean", 0.5))

    widths = 0.4 + 2.6 * np.array(edge_weights)

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=80,
        node_color=communities,
        cmap=plt.cm.tab10,
        alpha=0.9,
        ax=ax,
    )
    nx.draw_networkx_edges(
        graph,
        positions,
        width=widths,
        edge_color=edge_weights,
        edge_cmap=plt.cm.Blues,
        alpha=0.5,
        ax=ax,
    )

    if with_labels:
        labels = {n: graph.nodes[n].get("name", str(n)) for n in graph.nodes()}
        nx.draw_networkx_labels(graph, positions, labels=labels, font_size=7, ax=ax)

    ax.set_title(title)
    ax.set_axis_off()
    return ax


def draw_naive_network(
    graph: nx.Graph,
    title: str = "Naive engagement network",
    with_labels: bool = False,
    seed: int = 42,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    positions = nx.spring_layout(graph, seed=seed)
    communities = [graph.nodes[n].get("community", 0) for n in graph.nodes()]

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=80,
        node_color=communities,
        cmap=plt.cm.tab10,
        alpha=0.9,
        ax=ax,
    )
    nx.draw_networkx_edges(graph, positions, width=0.8, alpha=0.45, ax=ax)

    if with_labels:
        labels = {n: graph.nodes[n].get("name", str(n)) for n in graph.nodes()}
        nx.draw_networkx_labels(graph, positions, labels=labels, font_size=7, ax=ax)

    ax.set_title(title)
    ax.set_axis_off()
    return ax


def compare_networks(
    trust_graph: nx.Graph,
    naive_graph: nx.Graph,
    output_file: str = "outputs/network_comparison.png",
    seed: int = 42,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)

    draw_trust_network(trust_graph, title="Model 1: Trust-based", seed=seed, ax=axes[0])
    draw_naive_network(naive_graph, title="Model 2: Naive", seed=seed, ax=axes[1])

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
