"""Main simulation model with 5-phase lifecycle."""

import random
from typing import TYPE_CHECKING

import mesa
import networkx as nx
import numpy as np

from .config import AlgorithmType, AgentType, ModelConfig
from .entities import Post, Wrapper
from .user import User
from ..analysis.collector import SnapshotDataCollector
from ..analysis.community import build_trust_graph, detect_communities, find_bridge_nodes

if TYPE_CHECKING:
    pass


class TrustNetworkModel(mesa.Model):
    """Main simulation model with 5-phase lifecycle."""

    def __init__(self, num_users: int = 100, algorithm: str | AlgorithmType = "web_of_trust", seed: int = 42):
        super().__init__()

        # Support both string and enum input
        if isinstance(algorithm, AlgorithmType):
            algo_type = algorithm
        else:
            algo_map = {
                "web_of_trust": AlgorithmType.WOT,
                "engagement": AlgorithmType.ENGAGEMENT,
                "engagement_centralized": AlgorithmType.ENGAGEMENT_CENTRALIZED
            }
            algo_type = algo_map.get(algorithm, AlgorithmType.WOT)

        self.config = ModelConfig(
            num_users=num_users,
            algorithm=algo_type,
            seed=seed
        )

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.posts: list[Post] = []
        self._next_post_id = 0
        self._next_wrapper_id = 0

        # Dynamic network tracking
        self.new_follows_this_step = 0
        self.unfollows_this_step = 0

        # Historical tracking for visualizations
        self.cross_community_history: list[float] = []  # % cross-community per step
        self.community_flow_history: list[dict] = []  # Flow matrices over time

        # Create agents with type distribution
        self.agents_by_id: dict[int, User] = {}
        self._create_agents()
        self._setup_network()

        # Datacollector - metrics proving WoT superiority
        self.datacollector = SnapshotDataCollector({
            # Core comparison metrics (WoT should win on all of these)
            "disinformation_reach": lambda m: m.calc_disinformation_reach(),  # LOWER is better
            "quality_content_reach": lambda m: m.calc_quality_content_reach(),  # HIGHER is better
            "truth_alignment": lambda m: m.calc_truth_alignment(),  # HIGHER is better
            "echo_chamber_index": lambda m: m.calc_echo_chamber(),  # HIGHER is better (more cross-cluster links)
            "bridge_effectiveness": lambda m: m.calc_bridge_effectiveness(),  # HIGHER is better
            "belief_accuracy": lambda m: m.calc_avg_belief_accuracy(),  # HIGHER is better

            # Dynamic network metrics
            "avg_follows": lambda m: float(np.mean([len(u.out_follow_links) for u in m.agents_by_id.values()])),
            "new_follows_rate": lambda m: m.calc_new_follows_rate(),  # Discovery rate
            "unfollows_rate": lambda m: m.calc_unfollows_rate(),  # Churn rate

            # Supporting metrics
            "polarization_index": lambda m: m.calc_polarization(),  # Simple variance (can be misleading)
            "bimodality": lambda m: m.calc_bimodality(),  # NEGATIVE = two opposing camps (polarized)
            "group_polarization": lambda m: m.calc_group_polarization(),  # HIGHER = distinct political clusters
            "avg_annoyance": lambda m: float(np.mean([u.annoyance_tracker for u in m.agents_by_id.values()])),
            "total_posts": lambda m: len(m.posts),
            "total_wrappers": lambda m: sum(len(p.wrappers) for p in m.posts),
            "avg_expertise": lambda m: float(np.mean([np.mean(u.expertise) for u in m.agents_by_id.values()])),

            # Quality economy metrics
            "avg_quality_motivation": lambda m: m.calc_avg_quality_motivation(),
            "avg_post_quality": lambda m: m.calc_avg_post_quality(),
            "quality_posts_ratio": lambda m: m.calc_quality_posts_ratio(),

            # BOT INFILTRATION RESISTANCE METRICS (WoT should win)
            "avg_bot_trust": lambda m: m.calc_avg_bot_trust(),  # LOWER is better (bots distrusted)
            "bot_content_reach": lambda m: m.calc_bot_content_reach(),  # LOWER is better (bot posts suppressed)
            "bot_follow_count": lambda m: m.calc_bot_follow_count(),  # LOWER is better (bots isolated)

            # ENGAGEMENT-BASED PERSONALIZATION METRICS (Engagement algorithm only)
            "engagement_filter_bubble": lambda m: m.calc_engagement_filter_bubble(),  # HIGHER = stronger filter bubble
            "avg_engagement_quality_preference": lambda m: m.calc_avg_engagement_preference(),  # Tracks quality vs junk preference
        })

    def _create_agents(self) -> None:
        """Create agents with specified type distribution."""
        config = self.config
        n = config.num_users

        num_lurkers = int(n * config.lurker_ratio)
        num_active = int(n * config.active_ratio)
        num_bots = n - num_lurkers - num_active

        agent_id = 0

        # Lurkers
        for _ in range(num_lurkers):
            self.agents_by_id[agent_id] = User(self, agent_id, AgentType.LURKER)
            agent_id += 1

        # Active users
        for _ in range(num_active):
            self.agents_by_id[agent_id] = User(self, agent_id, AgentType.ACTIVE)
            agent_id += 1

        # Bots
        for _ in range(num_bots):
            self.agents_by_id[agent_id] = User(self, agent_id, AgentType.BOT)
            agent_id += 1

    def _setup_network(self) -> None:
        """Create initial follow network with optional belief-based clustering (echo chambers)."""
        n = self.config.num_users
        min_deg = self.config.min_degree
        degrees = [0] * n

        if self.config.initial_clustering == "belief":
            # Create political-position-based echo chambers
            # Assign each user to a political community based on their dominant position
            belief_communities = {}
            for agent_id, agent in self.agents_by_id.items():
                dominant_belief = int(np.argmax(np.abs(agent.political_position)))
                if dominant_belief not in belief_communities:
                    belief_communities[dominant_belief] = []
                belief_communities[dominant_belief].append(agent_id)

            # Connect with homophily bias (prefer same-political-position connections)
            for i in range(n):
                if i == 0:
                    continue

                my_belief_community = int(np.argmax(np.abs(self.agents_by_id[i].political_position)))
                same_community = belief_communities.get(my_belief_community, [])

                targets = []
                attempts = min_deg * 3

                while len(targets) < min_deg and attempts > 0:
                    # Homophily: prefer connecting to same belief community
                    if random.random() < self.config.homophily_bias and len(same_community) > 1:
                        # Connect within community (echo chamber formation)
                        candidates = [uid for uid in same_community if uid < i and uid not in targets]
                        if candidates:
                            weights = np.array([degrees[uid] + 1 for uid in candidates])
                            weights = weights / weights.sum()
                            target = int(np.random.choice(candidates, p=weights))
                        else:
                            # Fallback to random
                            target = random.randint(0, i - 1)
                    else:
                        # Cross-community connection (potential bridge)
                        target = random.randint(0, i - 1)

                    if target not in targets and target != i:
                        targets.append(target)
                    attempts -= 1

                # Ensure minimum degree
                while len(targets) < min_deg and len(targets) < i:
                    target = random.randint(0, i - 1)
                    if target not in targets:
                        targets.append(target)

                for target in targets:
                    self.agents_by_id[i].out_follow_links.add(target)
                    self.agents_by_id[target].out_follow_links.add(i)

                    # Initialize trust based on political similarity
                    my_positions = np.array(self.agents_by_id[i].political_position)
                    target_positions = np.array(self.agents_by_id[target].political_position)
                    political_similarity = 1.0 - np.mean(np.abs(my_positions - target_positions)) / 2.0

                    # Higher initial trust for similar political positions (echo chamber reinforcement)
                    base_trust = political_similarity * 0.7 + 0.3  # Range: 0.3-1.0

                    self.agents_by_id[i].direct_trust[target] = [
                        base_trust + random.random() * 0.2 - 0.1 for _ in self.config.categories
                    ]
                    self.agents_by_id[target].direct_trust[i] = [
                        base_trust + random.random() * 0.2 - 0.1 for _ in self.config.categories
                    ]

                    degrees[i] += 1
                    degrees[target] += 1

        else:
            # Barabási & Albert 1999: Preferential attachment creates scale-free networks
            # "Rich get richer" - new users connect to popular users proportional to degree
            # Results in power-law degree distribution (γ ~ 1.8-2.5)
            # BOT INFILTRATION RESISTANCE: Bots start isolated
            for i in range(n):
                if i == 0:
                    continue

                agent = self.agents_by_id[i]
                is_bot = (agent.agent_type == AgentType.BOT)

                # Bots get FEWER initial connections (cold start problem for Sybil resistance)
                target_degree = 1 if is_bot else min_deg

                targets = []
                attempts = min_deg * 2
                while len(targets) < target_degree and attempts > 0:
                    # Bots preferentially connect to other bots (Grinberg et al. 2019: bot coordination)
                    if is_bot:
                        # Try to find other bots first
                        bot_ids = [j for j in range(i)
                                  if self.agents_by_id[j].agent_type == AgentType.BOT]
                        if bot_ids and random.random() < 0.7:  # 70% chance to connect to bot
                            target = random.choice(bot_ids)
                        else:
                            # Fallback: try to infiltrate normal network
                            weights = np.array(degrees[:i]) + 1
                            weights = weights / weights.sum()
                            target = int(np.random.choice(range(i), p=weights))
                    else:
                        # Normal users: Barabási-Albert preferential attachment
                        # Bots have low degree, so preferential attachment naturally avoids them
                        weights = np.array(degrees[:i]) + 1
                        weights = weights / weights.sum()
                        target = int(np.random.choice(range(i), p=weights))

                    if target not in targets:
                        targets.append(target)
                    attempts -= 1

                for target in targets:
                    self.agents_by_id[i].out_follow_links.add(target)
                    self.agents_by_id[target].out_follow_links.add(i)

                    # Bots give high trust to other bots (coordination)
                    # Legitimate users give random initial trust
                    if is_bot and self.agents_by_id[target].agent_type == AgentType.BOT:
                        # Bot-to-bot: high mutual trust (coordination attack)
                        self.agents_by_id[i].direct_trust[target] = [
                            0.8 + random.random() * 0.2 for _ in self.config.categories
                        ]
                        self.agents_by_id[target].direct_trust[i] = [
                            0.8 + random.random() * 0.2 for _ in self.config.categories
                        ]
                    else:
                        # Normal connections: random initial trust
                        self.agents_by_id[i].direct_trust[target] = [
                            random.random() for _ in self.config.categories
                        ]
                        self.agents_by_id[target].direct_trust[i] = [
                            random.random() for _ in self.config.categories
                        ]

                    degrees[i] += 1
                    degrees[target] += 1

    def next_post_id(self) -> int:
        post_id = self._next_post_id
        self._next_post_id += 1
        return post_id

    def next_wrapper_id(self) -> int:
        wrapper_id = self._next_wrapper_id
        self._next_wrapper_id += 1
        return wrapper_id

    def step(self) -> None:
        """Execute 5-phase tick lifecycle."""
        self.datacollector.collect(self)

        # Reset step counters
        self.new_follows_this_step = 0
        self.unfollows_this_step = 0

        # Refresh effort budgets and update motivations (before Phase 1)
        if self.config.enable_effort_economy:
            for agent in self.agents_by_id.values():
                if agent.agent_type == AgentType.ACTIVE:
                    agent.effort_budget = self.config.effort_budget_per_step
                    agent.update_quality_motivation()

        # Phase 1: Write
        for agent in self.agents_by_id.values():
            agent.phase_write()

        # Phase 2: Fetch
        fetched_by_agent = {}
        for agent_id, agent in self.agents_by_id.items():
            fetched_by_agent[agent_id] = agent.phase_fetch()

        # Clear all outboxes AFTER all agents have fetched
        for agent in self.agents_by_id.values():
            agent.outbox = []

        # Phase 3: Read & Evaluate (includes dynamic follow updates)
        for agent_id, agent in self.agents_by_id.items():
            agent.phase_read_evaluate(fetched_by_agent[agent_id])

        # Phase 4: Exchange (Gossip)
        for agent in self.agents_by_id.values():
            agent.phase_exchange()

        # Phase 5: Expire
        self._expire_old_posts()

        # Update historical tracking
        self.update_flow_history()

        # Note: self.steps and self.time are auto-incremented by Mesa's base Model class

    def _expire_old_posts(self) -> None:
        """Garbage collection for old posts."""
        config = self.config

        # Remove posts exceeding TTL
        if config.post_ttl > 0:
            self.posts = [p for p in self.posts
                         if (self.steps - p.created_tick) < config.post_ttl]

        # Remove cold posts (no wrappers/engagement)
        if config.cold_post_ttl > 0:
            self.posts = [
                p for p in self.posts
                if p.wrappers or p.engagement_count > 0 or
                   (self.steps - p.created_tick) < config.cold_post_ttl
            ]

        # Cap total posts
        if config.max_posts > 0 and len(self.posts) > config.max_posts:
            self.posts.sort(key=lambda p: p.created_tick, reverse=True)
            self.posts = self.posts[:config.max_posts]

    # === METRICS ===

    def calc_polarization(self) -> float:
        """Variance of political positions across population.

        NOTE: Lower variance can mean either:
        - Political consensus (good)
        - Political homogenization (everyone becomes centrist - bad)
        Use bimodality and group_polarization for better insights.
        """
        all_positions = []
        for agent in self.agents_by_id.values():
            all_positions.extend(agent.political_position)
        return float(np.var(all_positions)) if all_positions else 0.0

    def calc_bimodality(self) -> float:
        """Bimodality index: Are positions clustered into two opposing camps?

        Returns kurtosis (excess kurtosis):
        - Negative values (< 0): Bimodal (two opposing camps) - POLARIZED
        - Positive values (> 0): Unimodal (single peak at center) - CONSENSUS/HOMOGENIZED
        - Around 0: Normal distribution

        For comparison: uniform distribution has kurtosis ≈ -1.2 (very bimodal)
        """
        from scipy.stats import kurtosis
        all_positions = []
        for agent in self.agents_by_id.values():
            all_positions.extend(agent.political_position)

        if len(all_positions) < 4:
            return 0.0

        # Excess kurtosis (Fisher's definition): negative = bimodal
        return float(kurtosis(all_positions, fisher=True))

    def calc_group_polarization(self) -> float:
        """Group polarization: Between-cluster variance vs within-cluster variance.

        Measures if political clusters are separated (high between-group variance)
        vs if positions within clusters are diverse (high within-group variance).

        Returns:
        - 0.0: No separation between groups (all positions mixed)
        - 1.0: Perfect separation (distinct camps, no overlap)
        - Higher = more polarized (distinct political camps)
        """
        # Get political clusters
        from wot_simulation.analysis.community import build_trust_graph, detect_communities
        graph = build_trust_graph(self)
        communities_dict = detect_communities(graph, method="belief")

        # Group positions by cluster
        from collections import defaultdict
        cluster_positions = defaultdict(list)

        for agent_id, agent in self.agents_by_id.items():
            cluster_id = communities_dict.get(agent_id, 0)
            cluster_positions[cluster_id].extend(agent.political_position)

        if len(cluster_positions) < 2:
            return 0.0

        # Calculate between-group variance (variance of cluster means)
        cluster_means = [np.mean(positions) for positions in cluster_positions.values() if positions]
        if not cluster_means:
            return 0.0
        between_var = float(np.var(cluster_means))

        # Calculate within-group variance (average variance within clusters)
        within_vars = [np.var(positions) for positions in cluster_positions.values() if len(positions) > 1]
        within_var = float(np.mean(within_vars)) if within_vars else 0.0

        # Polarization index: between / (between + within)
        # Ranges from 0 (no separation) to 1 (perfect separation)
        total_var = between_var + within_var
        if total_var == 0:
            return 0.0

        return between_var / total_var

    def calc_truth_alignment(self) -> float:
        """Average truth value of widely-seen posts."""
        if not self.posts:
            return 0.5

        # "Widely-seen" = posts with engagement > median
        engagements = [p.engagement_count for p in self.posts]
        if not engagements:
            return 0.5
        median_engagement = np.median(engagements)

        widely_seen = [p for p in self.posts if p.engagement_count >= median_engagement]
        if not widely_seen:
            return 0.5

        return float(np.mean([p.truth_value for p in widely_seen]))

    def calc_echo_chamber(self) -> float:
        """Ratio of cross-cluster trust links to internal links (always uses political-position-based clusters)."""
        # Always cluster by dominant political position for this metric (measures ideological bridging)
        clusters = {}
        for agent_id, agent in self.agents_by_id.items():
            dominant_belief = int(np.argmax(np.abs(agent.political_position)))
            if dominant_belief not in clusters:
                clusters[dominant_belief] = set()
            clusters[dominant_belief].add(agent_id)

        cross_links = 0
        internal_links = 0

        for agent_id, agent in self.agents_by_id.items():
            my_cluster = int(np.argmax(np.abs(agent.political_position)))
            for trust_target in agent.direct_trust.keys():
                if trust_target not in self.agents_by_id:
                    continue
                target_cluster = int(np.argmax(np.abs(self.agents_by_id[trust_target].political_position)))

                if target_cluster == my_cluster:
                    internal_links += 1
                else:
                    cross_links += 1

        total = cross_links + internal_links
        return cross_links / total if total > 0 else 0.0

    def calc_quality_spread(self, min_quality: float | None = None,
                           max_quality: float | None = None) -> float:
        """Network penetration depth of posts in quality range."""
        filtered = self.posts
        if min_quality is not None:
            filtered = [p for p in filtered if p.truth_value >= min_quality]
        if max_quality is not None:
            filtered = [p for p in filtered if p.truth_value <= max_quality]
        if not filtered:
            return 0.0
        return float(np.mean([p.engagement_count for p in filtered]))

    # === CENTRALIZED PLATFORM MECHANISMS ===

    def get_trending_posts(self, for_user_id: int) -> list[Post]:
        """Get viral/trending posts (centralized platform feature).

        Returns high-engagement posts from ANYONE (not just follows).
        This bypasses the social graph entirely - like Twitter's "Trending" tab.
        """
        if self.config.algorithm != AlgorithmType.ENGAGEMENT_CENTRALIZED:
            return []

        # Get recent posts with high engagement (viral content)
        recent_posts = [p for p in self.posts if (self.steps - p.created_tick) < 20]

        # Filter out posts user already saw
        user = self.agents_by_id.get(for_user_id)
        if not user:
            return []

        unseen = [p for p in recent_posts if p.unique_id not in user.seen_posts]

        # Sort by engagement (viral = high engagement)
        trending = sorted(unseen, key=lambda p: p.engagement_count, reverse=True)

        # Return top N trending posts
        return trending[:self.config.trending_pool_size]

    def get_discovery_posts(self, for_user_id: int) -> list[Post]:
        """Get personalized recommendations from non-follows (centralized feature).

        Returns posts the algorithm predicts user will engage with,
        from people user does NOT follow. Like YouTube recommendations.
        """
        if self.config.algorithm != AlgorithmType.ENGAGEMENT_CENTRALIZED:
            return []

        user = self.agents_by_id.get(for_user_id)
        if not user:
            return []

        # Get recent posts from non-follows
        recent_posts = [p for p in self.posts
                       if (self.steps - p.created_tick) < 30
                       and p.author.unique_id not in user.out_follow_links
                       and p.author.unique_id != for_user_id
                       and p.unique_id not in user.seen_posts]

        if not recent_posts:
            return []

        # Score based on personalization (engagement history)
        scored_recommendations = []
        for post in recent_posts:
            # Predict engagement based on user's history
            if len(user.engagement_history) > 5:
                avg_engaged_quality = np.mean(list(user.engagement_history))
                similarity = 1.0 - abs(post.truth_value - avg_engaged_quality)
                score = similarity * (post.engagement_count + 1) ** 0.5
            else:
                # No history: use engagement only
                score = (post.engagement_count + 1) ** 0.5

            scored_recommendations.append((post, score))

        # Sort by predicted engagement
        scored_recommendations.sort(key=lambda x: x[1], reverse=True)

        # Return top N recommendations
        return [post for post, score in scored_recommendations[:self.config.discovery_pool_size]]

    def calc_disinformation_reach(self) -> float:
        """Average reach of bot-generated disinformation (lower is better)."""
        bot_posts = [p for p in self.posts
                    if p.author.agent_type == AgentType.BOT and p.truth_value < 0.3]
        if not bot_posts:
            return 0.0
        return float(np.mean([p.engagement_count for p in bot_posts]))

    def calc_quality_content_reach(self) -> float:
        """Average reach of high-quality content (higher is better)."""
        quality_posts = [p for p in self.posts
                        if p.author.agent_type != AgentType.BOT and p.truth_value > 0.7]
        if not quality_posts:
            return 0.0
        return float(np.mean([p.engagement_count for p in quality_posts]))

    def calc_bridge_effectiveness(self) -> float:
        """Ratio of bridge nodes to total nodes (higher = better community bridging)."""
        graph = build_trust_graph(self)
        communities = detect_communities(graph)
        bridge_nodes = find_bridge_nodes(graph, communities, method="betweenness", threshold=0.10)

        # Count ALL agent types as potential bridges (lurkers, active, bots)
        total_nodes = len(self.agents_by_id)

        return len(bridge_nodes) / total_nodes if total_nodes > 0 else 0.0

    def calc_avg_belief_accuracy(self) -> float:
        """How closely beliefs align with ground truth (higher is better)."""
        # Compare belief accuracy state to actual expertise/truth
        accuracies = []
        for agent in self.agents_by_id.values():
            if agent.agent_type == AgentType.BOT:
                continue
            for category_idx in range(len(agent.belief_accuracy_state)):
                belief = agent.belief_accuracy_state[category_idx]
                expertise = agent.expertise[category_idx]
                # Beliefs should align with expertise
                accuracy = 1.0 - abs(belief - expertise)
                accuracies.append(accuracy)

        return float(np.mean(accuracies)) if accuracies else 0.5

    def calc_new_follows_rate(self) -> float:
        """Rate of new follows per step (discovery rate)."""
        return float(self.new_follows_this_step)

    def calc_unfollows_rate(self) -> float:
        """Rate of unfollows per step (churn rate)."""
        return float(self.unfollows_this_step)

    def calc_cross_community_percentage(self) -> float:
        """Calculate current % of cross-community post flow."""
        graph = build_trust_graph(self)
        communities = detect_communities(graph, method=self.config.community_method)

        flow_matrix = {}
        for agent_id, agent in self.agents_by_id.items():
            my_community = communities.get(agent_id, 0)
            for post, score in agent.feed:
                post_author_id = post.author.unique_id
                post_community = communities.get(post_author_id, 0)
                key = (post_community, my_community)
                flow_matrix[key] = flow_matrix.get(key, 0) + 1

        if not flow_matrix:
            return 0.0

        total_flow = sum(flow_matrix.values())
        cross_flow = sum(v for (s, t), v in flow_matrix.items() if s != t)

        return (cross_flow / total_flow * 100) if total_flow > 0 else 0.0

    def calc_avg_quality_motivation(self) -> float:
        """Average quality motivation among Active users."""
        active_users = [a for a in self.agents_by_id.values()
                       if a.agent_type == AgentType.ACTIVE]
        if not active_users:
            return 0.5

        if not self.config.enable_effort_economy:
            return 0.5

        return float(np.mean([u.quality_motivation for u in active_users]))

    def calc_avg_post_quality(self) -> float:
        """Average truth value of posts created in last 50 steps."""
        recent_posts = [p for p in self.posts if (self.steps - p.created_tick) < 50]
        if not recent_posts:
            return 0.5
        return float(np.mean([p.truth_value for p in recent_posts]))

    def calc_quality_posts_ratio(self) -> float:
        """Ratio of high-quality posts (truth > 0.7) to total recent posts."""
        recent_posts = [p for p in self.posts if (self.steps - p.created_tick) < 50]
        if not recent_posts:
            return 0.0

        quality_posts = [p for p in recent_posts if p.truth_value > 0.7]
        return len(quality_posts) / len(recent_posts)

    # === BOT INFILTRATION RESISTANCE METRICS ===

    def calc_avg_bot_trust(self) -> float:
        """Average trust score that legitimate users have toward bots.

        LOWER is better - indicates bots are distrusted and isolated.
        WoT should drive this toward 0 as bots post low-quality content.
        Engagement has no trust mechanism, so this should stay higher.
        """
        bots = [a for a in self.agents_by_id.values() if a.agent_type == AgentType.BOT]
        legit_users = [a for a in self.agents_by_id.values() if a.agent_type != AgentType.BOT]

        if not bots or not legit_users:
            return 0.5

        # Collect all trust scores from legitimate users toward bots
        trust_scores = []
        for user in legit_users:
            for bot in bots:
                if bot.unique_id in user.direct_trust:
                    trust_scores.extend(user.direct_trust[bot.unique_id])

        if not trust_scores:
            return 0.2  # Default low trust if no connections

        return float(np.mean(trust_scores))

    def calc_bot_content_reach(self) -> float:
        """Average number of users who see bot posts (recent 50 steps).

        LOWER is better - indicates bot content is being filtered out.
        WoT should suppress bot reach via trust filtering.
        Engagement should allow high bot reach (no filtering).
        """
        recent_bot_posts = [p for p in self.posts
                           if (self.steps - p.created_tick) < 50
                           and p.author.agent_type == AgentType.BOT]

        if not recent_bot_posts:
            return 0.0

        # Count how many users saw each bot post (approximation via engagement)
        total_reach = 0
        for post in recent_bot_posts:
            # Count users who have this post in seen_posts
            seen_by = sum(1 for agent in self.agents_by_id.values()
                         if post.unique_id in agent.seen_posts)
            total_reach += seen_by

        return total_reach / len(recent_bot_posts)

    def calc_bot_follow_count(self) -> float:
        """Average number of followers per bot.

        LOWER is better - indicates bots are being unfollowed/isolated.
        WoT should drive this down as users unfollow low-quality sources.
        Engagement has no quality-based unfollowing.
        """
        bots = [a for a in self.agents_by_id.values() if a.agent_type == AgentType.BOT]

        if not bots:
            return 0.0

        # Count how many users follow each bot (in-degree)
        follow_counts = []
        for bot in bots:
            followers = sum(1 for agent in self.agents_by_id.values()
                          if bot.unique_id in agent.out_follow_links)
            follow_counts.append(followers)

        return float(np.mean(follow_counts))

    # === ENGAGEMENT-BASED PERSONALIZATION METRICS ===

    def calc_engagement_filter_bubble(self) -> float:
        """Measure strength of engagement-based filter bubbles.

        HIGHER = stronger filter bubble (users stuck in engagement patterns)

        Calculates variance in users' engagement preferences.
        Low variance = users converging to similar preferences (homogeneous)
        High variance = users diverging to different preferences (filter bubbles)

        Only meaningful for Engagement algorithm.
        """
        if self.config.algorithm != AlgorithmType.ENGAGEMENT:
            return 0.0  # Not applicable to WoT

        users = [a for a in self.agents_by_id.values()
                if a.agent_type != AgentType.BOT]

        if not users:
            return 0.0

        # Collect engagement preferences (quality vs misinformation)
        preferences = []
        for user in users:
            if len(user.engagement_history) > 5:
                # Average quality of content user engages with
                avg_quality = np.mean(list(user.engagement_history))
                preferences.append(avg_quality)

        if len(preferences) < 2:
            return 0.0

        # High variance = users stuck in different filter bubbles
        # (Some see only quality, others see only misinformation)
        return float(np.var(preferences))

    def calc_avg_engagement_preference(self) -> float:
        """Average quality of content users engage with in Engagement algorithm.

        HIGHER = users engage with quality content
        LOWER = users engage with misinformation (filter bubble toward junk)

        Tracks whether engagement optimization pushes users toward quality or junk.
        """
        if self.config.algorithm != AlgorithmType.ENGAGEMENT:
            return 0.5  # Not applicable to WoT

        users = [a for a in self.agents_by_id.values()
                if a.agent_type != AgentType.BOT]

        if not users:
            return 0.5

        # Average quality of content users engage with
        all_preferences = []
        for user in users:
            if len(user.engagement_history) > 5:
                avg_quality = np.mean(list(user.engagement_history))
                all_preferences.append(avg_quality)

        if not all_preferences:
            return 0.5

        return float(np.mean(all_preferences))

    def update_flow_history(self):
        """Update historical tracking of cross-community flow (only every 5 steps)."""
        # Only update every N steps for performance
        if self.steps % 5 != 0:
            return

        cross_pct = self.calc_cross_community_percentage()
        self.cross_community_history.append(cross_pct)

