"""CLI smoke test: small deterministic run produces all documented outputs."""

import json
from pathlib import Path

from wot_simulation.cli import main


def test_cli_small_run(tmp_path: Path) -> None:
    exit_code = main(["--users", "20", "--steps", "5", "--seed", "3", "--out", str(tmp_path)])
    assert exit_code == 0

    names = {p.name for p in tmp_path.iterdir()}
    assert {
        "results_summary.csv",
        "wot_timeseries.csv",
        "engagement_timeseries.csv",
        "core_metrics_comparison.png",
        "degree_distribution.png",
        "run_metadata.json",
    } <= names

    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["configuration"]["users"] == 20
    assert metadata["configuration"]["steps"] == 5
    assert metadata["configuration"]["seed"] == 3
    assert set(metadata["topology"]) == {"wot", "engagement_centralized"}


def test_cli_is_deterministic(tmp_path: Path) -> None:
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    main(["--users", "15", "--steps", "4", "--seed", "9", "--out", str(out_a)])
    main(["--users", "15", "--steps", "4", "--seed", "9", "--out", str(out_b)])
    a = (out_a / "results_summary.csv").read_text()
    b = (out_b / "results_summary.csv").read_text()
    assert a == b
