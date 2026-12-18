"""Solara visualization components for Web of Trust simulation."""

from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import plotly.graph_objects as go
import solara
from mesa.visualization.components.matplotlib_components import update_counter

from ..analysis import build_trust_graph, detect_communities, find_bridge_nodes
from ..models import AgentType, AlgorithmType

if TYPE_CHECKING:
    from ..models import TrustNetworkModel


@solara.component
def TrustNetworkView(model: 'TrustNetworkModel'):
    """Dynamic network view with communities and bridge nodes (updates like NetLogo)."""
    update_counter.get()  # This makes it update on every step
    max_edges = 400

    graph = build_trust_graph(model)

    # Detect communities and bridge nodes
    communities = detect_communities(graph, method=model.config.community_method)
    # Use betweenness centrality - top 10% of central nodes that bridge communities
    bridge_nodes = find_bridge_nodes(graph, communities, method="betweenness", threshold=0.10)

    # Recompute layout every N steps for dynamic updates (like NetLogo)
    if not hasattr(model, "_viz_positions") or model.steps % 10 == 0:
        # Use community-aware layout
        model._viz_positions = nx.spring_layout(graph, seed=model.config.seed, iterations=50)

    if graph.number_of_edges() > max_edges:
        edges = list(graph.edges(data=True))
        sampled = edges[:max_edges]
        graph = graph.edge_subgraph([(u, v) for u, v, _ in sampled]).copy()

    positions = model._viz_positions

    # Build edge traces with trust-based coloring
    edge_traces = []
    for u, v, data in graph.edges(data=True):
        x0, y0 = positions.get(u, (0, 0))
        x1, y1 = positions.get(v, (0, 0))
        trust = data.get('trust_mean', 0.5)

        # Color edges by trust level
        if trust > 0.7:
            color = "rgba(0,255,0,0.4)"  # Green = high trust
        elif trust < 0.3:
            color = "rgba(255,0,0,0.4)"  # Red = low trust
        else:
            color = "rgba(128,128,128,0.2)"  # Gray = neutral

        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            line=dict(width=1, color=color),
            hoverinfo="none",
            mode="lines",
            showlegend=False
        ))

    traces = edge_traces

    # Build node traces by community
    community_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                       '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    community_nodes = {}
    for node_id in graph.nodes():
        comm_id = communities.get(node_id, 0)
        if comm_id not in community_nodes:
            community_nodes[comm_id] = []

        x, y = positions.get(node_id, (0, 0))
        agent_type = graph.nodes[node_id].get("agent_type", "lurker")
        is_bridge = node_id in bridge_nodes

        community_nodes[comm_id].append({
            'x': x, 'y': y, 'id': node_id,
            'type': agent_type, 'bridge': is_bridge
        })

    # Regular nodes by community
    for comm_id, nodes in community_nodes.items():
        regular_nodes = [n for n in nodes if not n['bridge']]
        if regular_nodes:
            xs = [n['x'] for n in regular_nodes]
            ys = [n['y'] for n in regular_nodes]
            texts = [f"Community {comm_id}<br>{n['type']}_{n['id']}" for n in regular_nodes]

            traces.append(go.Scatter(
                x=xs, y=ys,
                mode="markers",
                name=f"Community {comm_id}",
                text=texts,
                marker=dict(
                    size=8,
                    color=community_colors[comm_id % len(community_colors)],
                    line=dict(width=1, color='white')
                ),
                hoverinfo="text"
            ))

    # Bridge nodes (highlighted with larger size and border)
    all_bridge_nodes = [n for nodes in community_nodes.values() for n in nodes if n['bridge']]
    if all_bridge_nodes:
        xs = [n['x'] for n in all_bridge_nodes]
        ys = [n['y'] for n in all_bridge_nodes]
        texts = [f"BRIDGE NODE<br>Community {communities.get(n['id'], 0)}<br>{n['type']}_{n['id']}"
                for n in all_bridge_nodes]

        traces.append(go.Scatter(
            x=xs, y=ys,
            mode="markers",
            name="Bridge Nodes",
            text=texts,
            marker=dict(
                size=14,
                color='yellow',
                line=dict(width=3, color='black'),
                symbol='star'
            ),
            hoverinfo="text"
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Web of Trust Network (Step {model.steps}) - {len(set(communities.values()))} Communities, {len(bridge_nodes)} Bridges",
        showlegend=True,
        hovermode="closest",
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500,  # Fixed height so it doesn't get cut off
        autosize=True
    )

    solara.FigurePlotly(fig)


@solara.component
def CommunityPieChart(model: 'TrustNetworkModel'):
    """Pie chart showing community size distribution."""
    update_counter.get()

    graph = build_trust_graph(model)
    communities = detect_communities(graph, method=model.config.community_method)

    # Count users per community
    community_counts = {}
    for node_id, comm_id in communities.items():
        community_counts[comm_id] = community_counts.get(comm_id, 0) + 1

    if not community_counts:
        # Empty chart
        fig = go.Figure()
        fig.update_layout(title="No communities detected")
        solara.FigurePlotly(fig)
        return

    labels = [f"Community {i}" for i in community_counts.keys()]
    values = list(community_counts.values())

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.3,
        marker=dict(colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                           '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])
    )])

    fig.update_layout(
        title=f"Community Distribution (Step {model.steps})<br>{len(community_counts)} communities",
        height=300,
        margin=dict(l=10, r=10, t=60, b=10)
    )

    solara.FigurePlotly(fig)


@solara.component
def CrossCommunityFlow(model: 'TrustNetworkModel'):
    """Sankey diagram showing post flow between communities."""
    update_counter.get()

    graph = build_trust_graph(model)
    communities = detect_communities(graph, method=model.config.community_method)

    # Track post flow: which community's posts reach which communities
    flow_matrix = {}  # (source_comm, target_comm) -> count

    for agent_id, agent in model.agents_by_id.items():
        my_community = communities.get(agent_id, 0)

        # Check posts in my feed
        for post, score in agent.feed:
            post_author_id = post.author.unique_id
            post_community = communities.get(post_author_id, 0)

            key = (post_community, my_community)
            flow_matrix[key] = flow_matrix.get(key, 0) + 1

    if not flow_matrix:
        fig = go.Figure()
        fig.update_layout(title="No post flow detected yet")
        solara.FigurePlotly(fig)
        return

    # Build Sankey diagram
    all_communities = set()
    for (src, tgt), count in flow_matrix.items():
        all_communities.add(src)
        all_communities.add(tgt)

    comm_list = sorted(all_communities)
    comm_to_idx = {comm: idx for idx, comm in enumerate(comm_list)}

    sources = []
    targets = []
    values = []
    colors = []

    for (src_comm, tgt_comm), count in flow_matrix.items():
        sources.append(comm_to_idx[src_comm])
        targets.append(comm_to_idx[tgt_comm])
        values.append(count)

        # Color: green for cross-community, blue for within-community
        if src_comm == tgt_comm:
            colors.append('rgba(100,100,200,0.4)')  # Within community (blue)
        else:
            colors.append('rgba(100,200,100,0.4)')  # Cross community (green)

    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=[f"Comm {c}" for c in comm_list],
            color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'][:len(comm_list)]
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=colors
        )
    )])

    # Calculate cross-community percentage
    total_flow = sum(values)
    cross_flow = sum(v for (s, t), v in flow_matrix.items() if s != t)
    cross_pct = (cross_flow / total_flow * 100) if total_flow > 0 else 0

    fig.update_layout(
        title=f"Post Flow Between Communities (Step {model.steps})<br>"
              f"{cross_pct:.1f}% cross-community",
        height=300,
        margin=dict(l=10, r=10, t=60, b=10)
    )

    solara.FigurePlotly(fig)


@solara.component
def CrossCommunityTimeSeries(model: 'TrustNetworkModel'):
    """Historical view of cross-community flow percentage over time."""
    update_counter.get()

    if len(model.cross_community_history) < 2:
        fig = go.Figure()
        fig.update_layout(title="Cross-Community Flow History (collecting data...)")
        solara.FigurePlotly(fig)
        return

    # Steps are every 5th step (due to update interval)
    steps = [i * 5 for i in range(len(model.cross_community_history))]
    percentages = model.cross_community_history

    # Calculate trend (moving average)
    window = min(20, len(percentages) // 5) if len(percentages) > 10 else 1
    if window > 1:
        moving_avg = []
        for i in range(len(percentages)):
            start = max(0, i - window + 1)
            moving_avg.append(np.mean(percentages[start:i+1]))
    else:
        moving_avg = percentages

    fig = go.Figure()

    # Raw data
    fig.add_trace(go.Scatter(
        x=steps,
        y=percentages,
        mode='lines',
        name='Cross-Community %',
        line=dict(color='rgba(100,200,100,0.5)', width=1),
        hovertemplate='Step %{x}<br>Cross-Community: %{y:.1f}%<extra></extra>'
    ))

    # Trend line
    fig.add_trace(go.Scatter(
        x=steps,
        y=moving_avg,
        mode='lines',
        name=f'Trend (MA {window})',
        line=dict(color='green', width=3),
        hovertemplate='Step %{x}<br>Trend: %{y:.1f}%<extra></extra>'
    ))

    # Reference line at 50%
    fig.add_hline(y=50, line_dash="dash", line_color="gray",
                  annotation_text="50% (ideal balance)")

    current_avg = np.mean(percentages[-20:]) if len(percentages) >= 20 else np.mean(percentages)

    fig.update_layout(
        title=f"Cross-Community Flow Over Time<br>"
              f"Current (last 20 steps): {current_avg:.1f}%",
        xaxis_title="Simulation Step",
        yaxis_title="% Cross-Community",
        height=300,
        margin=dict(l=50, r=10, t=60, b=50),
        hovermode='x unified',
        showlegend=True,
        yaxis=dict(range=[0, 100])
    )

    solara.FigurePlotly(fig)


@solara.component
def CumulativeFlowMatrix(model: 'TrustNetworkModel'):
    """Cumulative cross-community flow heatmap with timeframe slider."""
    # Don't call update_counter here - let slider control updates

    # Timeframe state - initialize once
    timeframe, set_timeframe = solara.use_state(50)

    graph = build_trust_graph(model)
    communities = detect_communities(graph, method=model.config.community_method)

    # Get unique communities
    all_communities = sorted(set(communities.values()))

    if len(all_communities) < 2:
        with solara.Column():
            solara.Markdown("**Flow Matrix**: Need at least 2 communities")
        return

    # Calculate flow matrix
    lookback = min(timeframe, model.steps)
    flow_matrix = {}

    for agent_id, agent in model.agents_by_id.items():
        my_community = communities.get(agent_id, 0)

        # Count posts in feed from each community
        for post, score in agent.feed:
            post_author_id = post.author.unique_id
            post_community = communities.get(post_author_id, 0)

            # Only count recent posts (within timeframe)
            post_age = model.steps - post.created_tick
            if post_age <= lookback:
                key = (post_community, my_community)
                flow_matrix[key] = flow_matrix.get(key, 0) + 1

    # Build heatmap matrix
    n = len(all_communities)
    matrix = np.zeros((n, n))

    for (src, tgt), count in flow_matrix.items():
        if src in all_communities and tgt in all_communities:
            src_idx = all_communities.index(src)
            tgt_idx = all_communities.index(tgt)
            matrix[src_idx, tgt_idx] = count

    # Normalize by row (what % of community X's posts go to community Y)
    # Fix numpy warning by using np.divide with where parameter
    row_sums = matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        matrix_pct = np.divide(matrix, row_sums, where=row_sums>0) * 100
        matrix_pct = np.nan_to_num(matrix_pct, nan=0.0)

    fig = go.Figure(data=go.Heatmap(
        z=matrix_pct,
        x=[f"→ Comm {c}" for c in all_communities],
        y=[f"Comm {c} →" for c in all_communities],
        colorscale='RdYlGn',
        text=matrix_pct,
        texttemplate='%{text:.0f}%',
        textfont={"size": 10},
        hovertemplate='From %{y}<br>To %{x}<br>%{z:.1f}% of posts<extra></extra>',
        colorbar=dict(title="% of posts")
    ))

    fig.update_layout(
        title=f"Where Posts Flow (Last {lookback} Steps)<br>"
              f"Diagonal = Within-Community | Off-Diagonal = Cross-Community",
        xaxis_title="Posts Reach →",
        yaxis_title="Posts From ↓",
        height=350,
        margin=dict(l=80, r=10, t=70, b=50)
    )

    with solara.Column():
        solara.FigurePlotly(fig)

        # Slider below the heatmap
        solara.SliderInt(
            label=f"Timeframe: Last {timeframe} steps",
            value=timeframe,
            on_value=set_timeframe,
            min=10,
            max=max(100, model.steps),
            step=10
        )


@solara.component
def EffortEconomyDashboard(model: 'TrustNetworkModel'):
    """Comprehensive dashboard for effort economy metrics."""
    update_counter.get()

    if not model.config.enable_effort_economy:
        with solara.Column():
            solara.Markdown("**Effort Economy**: Disabled")
        return

    active_users = [a for a in model.agents_by_id.values() if a.agent_type == AgentType.ACTIVE]

    if not active_users:
        with solara.Column():
            solara.Markdown("**Effort Economy**: No active users")
        return

    # Get current metrics
    avg_motivation = float(np.mean([u.quality_motivation for u in active_users]))
    avg_budget = float(np.mean([u.effort_budget for u in active_users]))

    # Get recent posts
    recent_posts = [p for p in model.posts if (model.steps - p.created_tick) < 50]
    active_posts = [p for p in recent_posts if p.author.agent_type == AgentType.ACTIVE]
    bot_posts = [p for p in recent_posts if p.author.agent_type == AgentType.BOT]

    avg_active_quality = float(np.mean([p.truth_value for p in active_posts])) if active_posts else 0.5
    avg_bot_quality = float(np.mean([p.truth_value for p in bot_posts])) if bot_posts else 0.1

    # Create dashboard
    with solara.Column():
        solara.Markdown("### 🎯 Effort Economy Dashboard")

        # Summary cards
        with solara.Columns([1, 1, 1, 1]):
            with solara.Card("Quality Motivation", elevation=2):
                solara.Markdown(f"### {avg_motivation:.2f}")
                solara.Markdown("_0=spam, 1=quality_")

            with solara.Card("Avg Effort Budget", elevation=2):
                solara.Markdown(f"### {avg_budget:.1f}")
                solara.Markdown(f"_/{model.config.effort_budget_per_step:.0f} per step_")

            with solara.Card("Active Posts Quality", elevation=2):
                solara.Markdown(f"### {avg_active_quality:.2f}")
                solara.Markdown(f"_vs {avg_bot_quality:.2f} bots_")

            with solara.Card("Active Users", elevation=2):
                solara.Markdown(f"### {len(active_users)}")
                solara.Markdown(f"_({len(active_posts)} posts)_")

        # Quality distribution histogram
        if active_posts:
            quality_values = [p.truth_value for p in active_posts]
            bot_quality_values = [p.truth_value for p in bot_posts] if bot_posts else []

            fig = go.Figure()

            # Active users histogram
            fig.add_trace(go.Histogram(
                x=quality_values,
                name='Active Users',
                nbinsx=20,
                marker_color='green',
                opacity=0.7
            ))

            # Bot histogram
            if bot_quality_values:
                fig.add_trace(go.Histogram(
                    x=bot_quality_values,
                    name='Bots',
                    nbinsx=20,
                    marker_color='red',
                    opacity=0.7
                ))

            fig.update_layout(
                title=f"Post Quality Distribution (Last 50 Steps)",
                xaxis_title="Truth Value",
                yaxis_title="Number of Posts",
                barmode='overlay',
                height=250,
                margin=dict(l=50, r=10, t=40, b=40),
                showlegend=True
            )

            solara.FigurePlotly(fig)

        # Motivation trend per user
        users_with_history = [u for u in active_users if len(u.effort_history) > 0]

        if users_with_history:
            fig = go.Figure()

            for user in users_with_history[:5]:  # Show top 5 active posters
                if len(user.effort_history) > 1:
                    qualities = [q for q, _ in user.effort_history]
                    steps = list(range(len(qualities)))

                    fig.add_trace(go.Scatter(
                        x=steps,
                        y=qualities,
                        mode='lines+markers',
                        name=f'User {user.unique_id}',
                        line=dict(width=2),
                        marker=dict(size=4)
                    ))

            fig.add_hline(
                y=0.5,
                line_dash="dash",
                line_color="gray",
                annotation_text="Neutral (0.5)"
            )

            fig.update_layout(
                title="Quality Choices Over Time (Top 5 Active Posters)",
                xaxis_title="Post Number",
                yaxis_title="Quality Chosen",
                height=250,
                margin=dict(l=50, r=10, t=40, b=40),
                showlegend=True
            )

            solara.FigurePlotly(fig)


@solara.component
def QualityVsEngagementScatter(model: 'TrustNetworkModel'):
    """Scatter plot showing relationship between post quality and engagement."""
    update_counter.get()

    if not model.config.enable_effort_economy:
        return

    active_users = [a for a in model.agents_by_id.values() if a.agent_type == AgentType.ACTIVE]

    # Collect data from effort history
    quality_data = []
    engagement_data = []
    colors = []

    for user in active_users:
        for quality, engagement in user.effort_history:
            quality_data.append(quality)
            engagement_data.append(engagement)
            # Color by algorithm
            colors.append('green' if model.config.algorithm == AlgorithmType.WOT else 'red')

    if len(quality_data) < 2:
        with solara.Column():
            solara.Markdown("**Quality vs Engagement**: Not enough data yet")
        return

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=quality_data,
        y=engagement_data,
        mode='markers',
        marker=dict(
            size=8,
            color=colors[0] if colors else 'blue',  # Use first color
            opacity=0.6,
            line=dict(width=1, color='white')
        ),
        text=[f"Q: {q:.2f}, E: {e}" for q, e in zip(quality_data, engagement_data)],
        hoverinfo='text'
    ))

    # Add trendline if enough data
    if len(quality_data) >= 5:
        z = np.polyfit(quality_data, engagement_data, 1)
        p = np.poly1d(z)
        x_trend = np.linspace(min(quality_data), max(quality_data), 100)
        y_trend = p(x_trend)

        fig.add_trace(go.Scatter(
            x=x_trend,
            y=y_trend,
            mode='lines',
            name='Trend',
            line=dict(color='black', width=2, dash='dash')
        ))

    algorithm_name = "WoT" if model.config.algorithm == AlgorithmType.WOT else "Engagement"

    fig.update_layout(
        title=f"Quality vs Engagement ({algorithm_name})<br>"
              f"<sub>Positive slope = quality pays off | Flat/negative = spam wins</sub>",
        xaxis_title="Post Quality (Truth Value)",
        yaxis_title="Engagement Received",
        height=300,
        margin=dict(l=50, r=10, t=60, b=40),
        showlegend=True
    )

    solara.FigurePlotly(fig)
