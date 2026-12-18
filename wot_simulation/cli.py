"""Deterministic command-line entry point for the WoT vs Engagement comparison.

Runs both ranking algorithms on identical agent populations (same seed), then
writes metric time series, a summary table, and plots to an output directory.

Example:
    python -m wot_simulation.cli --users 200 --steps 200 --seed 42 --out docs/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .analysis.network_metrics import compute_network_metrics
from .analysis.community import build_trust_graph, detect_communities
from .models import AlgorithmType, AgentType, TrustNetworkModel

# (metric column, human label, lower is better)
SCORECARD_METRICS = [
    ("disinformation_reach", "Disinformation reach", True),
    ("quality_content_reach", "Quality content reach", False),
    ("truth_alignment", "Truth alignment", False),
    ("echo_chamber_index", "Cross-community bridging", False),
    ("new_follows_rate", "Discovery rate", False),
    ("avg_quality_motivation", "Quality motivation", False),
    ("avg_post_quality", "Post quality", False),
]

ALGORITHMS = (
    ("wot", AlgorithmType.WOT, "Web of Trust"),
    ("engagement_centralized", AlgorithmType.ENGAGEMENT_CENTRALIZED, "Engagement (centralized)"),
)


def run_one(algorithm: AlgorithmType, users: int, steps: int, seed: int) -> TrustNetworkModel:
    """Run one simulation to completion and return the final model."""
    model = TrustNetworkModel(num_users=users, algorithm=algorithm, seed=seed)
    for _ in range(steps):
        model.step()
    return model


def tail_mean(frame: pd.DataFrame, column: str, tail: int = 20) -> float:
    """Mean of the last `tail` recorded steps of a metric."""
    return float(frame[column].tail(tail).mean())


def build_scorecard(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare algorithms on the scorecard metrics (mean of the last 20 steps)."""
    rows = []
    for column, label, lower_is_better in SCORECARD_METRICS:
        values = {name: tail_mean(frame, column) for name, frame in frames.items()}
        wot, eng = values["wot"], values["engagement_centralized"]
        if lower_is_better:
            winner = "WoT" if wot < eng else "Engagement"
            diff = (eng - wot) / eng * 100 if eng > 0 else 0.0
        else:
            winner = "WoT" if wot > eng else "Engagement"
            diff = (wot - eng) / eng * 100 if eng > 0 else 0.0
        rows.append(
            {
                "Metric": label,
                "WoT": round(wot, 4),
                "Engagement": round(eng, 4),
                "Winner": winner,
                "Difference_%": round(abs(diff), 1),
                "Better_When": "Lower" if lower_is_better else "Higher",
            }
        )
    return pd.DataFrame(rows)


def plot_timeseries(frames: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Plot the five core comparison metrics over time."""
    metrics = [
        ("disinformation_reach", "Disinformation reach (lower is better)"),
        ("quality_content_reach", "Quality content reach (higher is better)"),
        ("truth_alignment", "Truth alignment (higher is better)"),
        ("echo_chamber_index", "Cross-community bridging (higher is better)"),
        ("avg_post_quality", "Average post quality (higher is better)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, (column, title) in zip(axes, metrics):
        ax.plot(frames["wot"].index, frames["wot"][column], color="tab:green", label="Web of Trust")
        ax.plot(
            frames["engagement_centralized"].index,
            frames["engagement_centralized"][column],
            color="tab:red",
            label="Engagement",
        )
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].axis("off")
    fig.suptitle("Core comparison metrics: Web of Trust vs Engagement")
    fig.tight_layout()
    fig.savefig(out_dir / "core_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_degree_distributions(models: dict[str, TrustNetworkModel], out_dir: Path) -> None:
    """Log-log rank/degree plot of the final trust networks."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, color, label in (
        ("wot", "tab:green", "Web of Trust"),
        ("engagement_centralized", "tab:red", "Engagement"),
    ):
        graph = build_trust_graph(models[name])
        degrees = sorted((d for _, d in graph.degree()), reverse=True)
        gamma = compute_network_metrics(graph)["power_law_exponent"]
        ax.loglog(range(1, len(degrees) + 1), degrees, "o-", color=color, alpha=0.7,
                  label=f"{label} (fitted gamma={gamma:.2f})")
    ax.set_xlabel("Rank (log scale)")
    ax.set_ylabel("Degree (log scale)")
    ax.set_title("Degree distribution of final trust networks")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "degree_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wot-compare",
        description="Deterministic WoT vs Engagement feed-ranking comparison.",
    )
    parser.add_argument("--users", type=int, default=200, help="number of user agents (default: 200)")
    parser.add_argument("--steps", type=int, default=200, help="simulation steps (default: 200)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--tail", type=int, default=20, help="steps averaged for the scorecard (default: 20)")
    parser.add_argument("--out", type=Path, default=Path("docs/results"), help="output directory")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    models: dict[str, TrustNetworkModel] = {}
    for key, algo_type, label in ALGORITHMS:
        print(f"Running {label} ({args.users} users, {args.steps} steps, seed {args.seed})...")
        model = run_one(algo_type, args.users, args.steps, args.seed)
        models[key] = model
        frames[key] = model.datacollector.get_model_vars_dataframe()

    scorecard = build_scorecard(frames)
    scorecard.to_csv(args.out / "results_summary.csv", index=False)
    frames["wot"].to_csv(args.out / "wot_timeseries.csv")
    frames["engagement_centralized"].to_csv(args.out / "engagement_timeseries.csv")

    plot_timeseries(frames, args.out)
    plot_degree_distributions(models, args.out)

    topology = {}
    for key, model in models.items():
        graph = build_trust_graph(model)
        communities = detect_communities(graph, method="belief")
        metrics = compute_network_metrics(graph, communities)
        topology[key] = {
            "nodes": metrics["num_nodes"],
            "edges": metrics["num_edges"],
            "avg_clustering": round(metrics["avg_clustering"], 3),
            "power_law_exponent": round(metrics["power_law_exponent"], 3),
            "modularity": round(metrics.get("modularity", 0.0), 3),
        }

    summary = {
        "configuration": {
            "users": args.users,
            "steps": args.steps,
            "seed": args.seed,
            "scorecard_tail_steps": args.tail,
            "agent_mix": {
                "lurkers": model.config.lurker_ratio,
                "active": model.config.active_ratio,
                "bots": model.config.bot_ratio,
            },
        },
        "topology": topology,
        "bot_share_of_active_agents": {
            key: round(
                sum(1 for a in m.agents_by_id.values() if a.agent_type == AgentType.BOT) / args.users, 4
            )
            for key, m in models.items()
        },
    }
    (args.out / "run_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n" + scorecard.to_string(index=False))
    print(f"\nWrote results to {args.out}/: results_summary.csv, *_timeseries.csv, "
          "core_metrics_comparison.png, degree_distribution.png, run_metadata.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
