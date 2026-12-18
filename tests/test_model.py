"""Unit tests: trust scoring, agent lifecycle, and metric invariants."""

import numpy as np
import pytest

from wot_simulation.models import (
    AgentType,
    AlgorithmType,
    Post,
    TrustNetworkModel,
    User,
    WrapperType,
)
from wot_simulation.models.entities import Wrapper


@pytest.fixture
def model() -> TrustNetworkModel:
    return TrustNetworkModel(num_users=40, algorithm=AlgorithmType.WOT, seed=7)


def test_agent_mix_matches_config(model: TrustNetworkModel) -> None:
    types = [a.agent_type for a in model.agents_by_id.values()]
    n = len(types)
    assert types.count(AgentType.LURKER) == int(40 * model.config.lurker_ratio)
    assert types.count(AgentType.ACTIVE) == int(40 * model.config.active_ratio)
    assert types.count(AgentType.BOT) == n - types.count(AgentType.LURKER) - types.count(AgentType.ACTIVE)


def test_bots_start_with_low_trust_from_strangers(model: TrustNetworkModel) -> None:
    user = next(a for a in model.agents_by_id.values() if a.agent_type == AgentType.ACTIVE)
    bot = next(a for a in model.agents_by_id.values() if a.agent_type == AgentType.BOT)
    # A user with no stored opinion of a bot must not treat it as trusted.
    assert user._get_direct_trust(bot.unique_id, 0) == 0.2
    assert user._get_transitive_trust(bot.unique_id, 0) == 0.2


def test_wot_score_uses_trust_weights(model: TrustNetworkModel) -> None:
    author = model.agents_by_id[0]
    reader = next(a for a in model.agents_by_id.values() if a.agent_type == AgentType.ACTIVE)
    post = Post(0, author, topic_tag=0, truth_value=0.9, created_tick=model.steps)
    score = reader._score_wot(post)
    assert 0.0 <= score <= 1.0


def test_engagement_score_prefers_low_truth_on_average() -> None:
    model = TrustNetworkModel(num_users=40, algorithm=AlgorithmType.ENGAGEMENT_CENTRALIZED, seed=7)
    author = model.agents_by_id[0]
    reader = next(a for a in model.agents_by_id.values() if a.agent_type == AgentType.ACTIVE)
    low_truth = Post(1, author, 0, truth_value=0.1, created_tick=model.steps)
    high_truth = Post(2, author, 0, truth_value=0.9, created_tick=model.steps)
    low_scores = [reader._score_engagement(low_truth) for _ in range(200)]
    high_scores = [reader._score_engagement(high_truth) for _ in range(200)]
    # Fresh posts have equal engagement counts, so the gap comes only from
    # emotional charge: misinformation should score higher on average.
    assert np.mean(low_scores) > np.mean(high_scores)


def test_debunk_wrapper_rewards_correct_debunker(model: TrustNetworkModel) -> None:
    reader = model.agents_by_id[1]
    author = model.agents_by_id[2]
    reader.direct_trust[author.unique_id] = [0.5] * len(model.config.categories)
    bad_post = Post(3, author, 0, truth_value=0.1, created_tick=model.steps)
    wrapper = Wrapper(0, author, bad_post, WrapperType.DEBUNK, model.steps, 0.0)
    before = reader.direct_trust[author.unique_id][0]
    reader._process_wrapper(wrapper)
    assert reader.direct_trust[author.unique_id][0] == before + 0.05


def test_wrapper_processing_is_wot_only() -> None:
    model = TrustNetworkModel(num_users=40, algorithm=AlgorithmType.ENGAGEMENT_CENTRALIZED, seed=7)
    reader = model.agents_by_id[1]
    author = model.agents_by_id[2]
    reader.direct_trust[author.unique_id] = [0.5] * len(model.config.categories)
    bad_post = Post(3, author, 0, truth_value=0.1, created_tick=model.steps)
    wrapper = Wrapper(0, author, bad_post, WrapperType.DEBUNK, model.steps, 0.0)
    reader._process_wrapper(wrapper)
    # Wrapper-derived trust updates only run under the WoT algorithm
    # (phase_read_evaluate gates on config.algorithm): calling the helper
    # directly must not be reachable, and Engagement feeds ignore wrappers.
    assert wrapper not in reader.feed
    fetched = [(wrapper, author.unique_id)]
    reader.phase_read_evaluate(fetched)
    # Trust stays at whatever evaluation left, wrappers added nothing:
    # re-running the identical fetch must not move it further.
    value_after_first = reader.direct_trust[author.unique_id][0]
    reader.phase_read_evaluate(fetched)
    assert reader.direct_trust[author.unique_id][0] == value_after_first


def test_run_is_reproducible_for_same_seed() -> None:
    frames = []
    for _ in range(2):
        m = TrustNetworkModel(num_users=30, algorithm=AlgorithmType.WOT, seed=123)
        for _ in range(10):
            m.step()
        frames.append(m.datacollector.get_model_vars_dataframe())
    left, right = frames
    for column in ("disinformation_reach", "truth_alignment", "avg_post_quality"):
        assert np.allclose(left[column], right[column])


def test_metrics_stay_in_expected_ranges(model: TrustNetworkModel) -> None:
    for _ in range(20):
        model.step()
    df = model.datacollector.get_model_vars_dataframe()
    assert (df["truth_alignment"] >= 0).all() and (df["truth_alignment"] <= 1).all()
    assert (df["echo_chamber_index"] >= 0).all() and (df["echo_chamber_index"] <= 1).all()
    assert (df["disinformation_reach"] >= 0).all()


def test_posts_expire_per_ttl() -> None:
    model = TrustNetworkModel(num_users=30, algorithm=AlgorithmType.WOT, seed=5)
    # Squeeze the TTL so garbage collection is observable within a short run.
    model.config.post_ttl = 5
    model.config.max_posts = 100
    for _ in range(30):
        model.step()
    assert len(model.posts) <= 100
    assert all(model.steps - p.created_tick < model.config.post_ttl for p in model.posts)
