# Web of Trust vs Engagement Feed Ranking — Simulation Study

[![CI](https://github.com/nod3zer0/wot-engagement-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/nod3zer0/wot-engagement-simulation/actions/workflows/ci.yml)

An agent-based simulation (Mesa framework) that compares two feed-ranking
algorithms on the same population of simulated social-media users:

- **Web of Trust (WoT)** — content is ranked by per-topic trust scores:
  direct trust, gossip-propagated transitive trust, and endorsement ratings
  from people you trust.
- **Engagement (centralized)** — content is ranked by emotional charge,
  engagement count, personalization to past engagement, and a viral boost,
  with discovery/trending feeds injecting non-followed content, as on
  Facebook, Twitter/X, or YouTube.

The research question (IV124 *Advanced Networks* term project, Masaryk
University): does trust-based ranking reduce disinformation reach and echo
chambers compared with engagement-based ranking?

> **What this is and is not.** Everything here is *simulation evidence*: it
> shows that the mechanisms written into this model produce these outcomes,
> not that any real platform behaves this way. All results come from a
> 200-user, 200-step seeded run of a deliberately simplified model; see
> [Limitations](#limitations) before drawing conclusions.

## How the simulation works

Each agent is one of three types (participation-inequality distribution):

| Type | Share | Behaviour |
|---|---|---|
| Lurker | 87 % | reads, rates, learns trust; never publishes |
| Active | 11 % | publishes posts; issues public ENDORSE/DEBUNK wrappers |
| Bot | 2 % | posts disinformation (truth ≈ 0.1–0.2), coordinate-endorse other bots, exempt from effort costs |

Every tick runs five phases:

1. **Write** — agents create posts/wrappers into their outbox (active users
   pay effort costs; higher-quality posts cost more).
2. **Fetch** — agents pull posts and wrappers from followed users' outboxes;
   the engagement algorithm additionally injects discovery and trending
   content from non-followed accounts.
3. **Read & evaluate** — posts are scored by the configured algorithm,
   filtered by threshold, and the top posts are "read": users update beliefs,
   trust, political positions, and follow relationships.
4. **Exchange (gossip)** — WoT users exchange trust tables; transitive trust
   is recomputed as `max(trust_in_friend × friend's trust in target)`.
5. **Expire** — posts past their TTL, or with no engagement, are dropped.

Content evaluation uses the same three-factor model for both algorithms
(50 % quality signal based on expertise, plus social proof, plus political
confirmation bias) — only the *weights* differ: WoT counts trusted-friend
endorsements (35 %) over political alignment (15 %); engagement counts viral
popularity (20 %) over political alignment (30 %).

## Installation

Requires Python 3.11+.

```bash
git clone https://github.com/nod3zer0/wot-engagement-simulation.git
cd wot-engagement-simulation
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

For the interactive Solara UI add the optional extras: `pip install -e .[ui]`.

## Reproducing the results

One deterministic command regenerates every published number and figure:

```bash
python -m wot_simulation.cli --users 200 --steps 200 --seed 42 --out docs/results
```

On a laptop this takes roughly 10 minutes (the engagement run dominates).
The command writes to `docs/results/`:

| File | Content |
|---|---|
| `results_summary.csv` | scorecard: both algorithms on 7 metrics, mean of the last 20 steps |
| `wot_timeseries.csv` / `engagement_timeseries.csv` | full per-step metric time series (25 metrics each) |
| `core_metrics_comparison.png` | five key metrics over time, both algorithms |
| `degree_distribution.png` | log-log degree distribution of both final trust networks |
| `run_metadata.json` | configuration, network topology summary, agent mix |

Same arguments → same outputs; a test (`tests/test_cli.py`) re-runs the CLI
twice and asserts the scorecards are byte-identical.

To use different parameters, adjust `--users`, `--steps`, `--seed`; the
README tables below always refer to the default run above.

## Results (from the committed default run)

Mean of the last 20 steps of the default 200-user × 200-step run (seed 42):

| Metric | WoT | Engagement | Better when |
|---|---:|---:|---|
| Disinformation reach | 0.17 | 140.42 | lower |
| Quality content reach | 122.61 | 0.10 | higher |
| Truth alignment | 0.60 | 0.34 | higher |
| Cross-community bridging | 0.68 | 0.42 | higher |
| Discovery rate (new follows/step) | 56.60 | 40.45 | higher |
| Quality motivation | 0.66 | 0.47 | higher |
| Post quality | 0.56 | 0.37 | higher |

![Core metrics comparison](docs/results/core_metrics_comparison.png)

![Degree distribution](docs/results/degree_distribution.png)

Reading of the table:

- **Direction is consistent in this run**, but the extreme gaps are warnings about the model, not calibrated effect sizes. An approximately 820× difference in disinformation reach and near-zero engagement with quality content are not plausible predictions for real platforms.
- **The scoring regime dominates the outcome.** Hard trust thresholds, static bot coordination, and no baseline organic reach for quality content make the large percentages unsuitable for claims about production systems.
- The published CSV and figures are generated by the CLI without scaling or manual editing. Re-running the command above regenerates the same evidence.

## Verifying the implementation

```bash
pip install -e .[dev]
python -m pytest tests
```

20 tests cover: agent-type mix and bot isolation defaults, trust scoring
weights and stranger distrust, wrapper-based trust updates being WoT-only,
engagement scoring favouring low-truth content on average, seed-level
reproducibility, metric ranges, post TTL garbage collection, trust-graph
consistency, community partition and bridge-node conditions, network metrics,
and CLI output completeness + determinism.

## Interactive UI (optional, untested)

The original project included a Solara dashboard showing the network graph,
communities, cross-community flow, and effort-economy panels. It is shipped
under the `ui` extra and kept best-effort — CI does not exercise it:

```bash
pip install -e .[ui]
```

Launch it by pointing Solara at a small driver script that constructs
`TrustNetworkModel` and registers the components from
`wot_simulation/visualization` (the original driver scripts were not part of
the cleaned source and are not reproduced here).

## Architecture

![Architecture](docs/architecture.svg)

Package layout:

```
wot_simulation/
├── models/       Mesa model, User agent (5-phase lifecycle), Post/Wrapper, config
├── analysis/     trust-graph building, community detection, bridges, network metrics
├── visualization/  Solara components (optional)
├── cli.py        deterministic comparison entry point
└── network_model.py  small static stochastic-block-model comparison utility
docs/
├── adr/0001-publication.md   publication decisions
└── results/                  committed CLI outputs
```

## Limitations

- **Simulation, not empirical evidence.** The model encodes hypotheses about
  mechanisms; it does not measure real platforms.
- **Magnitudes are not calibrated.** The disinformation-reach and
  quality-reach gaps are larger than empirical studies suggest; both the
  original report and this README treat the direction, not the size, as the
  finding.
- **Topology is small-world, not scale-free.** Fitted power-law exponents
  (γ = 0.866 for WoT and 0.882 for engagement in the committed run) are below the 1.8–2.5 range of real
  social networks, because dynamic follow/unfollow prevents hub formation.
  This likely *understates* the engagement algorithm's vulnerability, since
  real platforms have frozen celebrity hubs.
- **Adversary is static.** Bots use one fixed coordination strategy; no
  Sybil/eclipse/astroturfing escalation, no platform countermeasures, no
  economic incentives.
- **Scale and time.** 200 agents, 200 hourly steps, 10 topic categories —
  orders of magnitude below real platforms.
- **Bimodality metric caveat.** The `bimodality` collector uses excess
  kurtosis, which is not a valid bimodality test (a uniform distribution also
  has negative kurtosis). It is retained only because it feeds no published
  conclusion; the polarization analysis relies on `polarization_index`
  (variance) and `group_polarization` (between/within variance), which are
  interpreted in the report with this caveat.

## Documentation

- [`docs/adr/0001-publication.md`](docs/adr/0001-publication.md) — what was
  extracted, dropped, and why the history was restarted; licensing decision.
- [`docs/results/`](docs/results/) — committed outputs of the default run.

## Authors and attribution

- **René Češka** — sole author: simulation model and agent lifecycle, trust
  scoring and gossip protocol, effort economy, metrics and analysis modules,
  the original analysis notebook, and the publication cleanup (CLI entry
  point, tests, CI, README, architecture diagram).

## License

[AGPL-3.0](LICENSE) — the project had no license during development; AGPL-3.0
was chosen at publication time (see the ADR).
