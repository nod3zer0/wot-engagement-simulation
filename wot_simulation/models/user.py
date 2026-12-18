"""User agent class with 5-phase lifecycle."""

import random
from collections import deque
from typing import TYPE_CHECKING

import mesa
import numpy as np

from .config import AgentType, AlgorithmType, WrapperType
from .entities import Post, Wrapper

if TYPE_CHECKING:
    from .simulation import TrustNetworkModel


class User(mesa.Agent):
    """Base user agent with 5-phase lifecycle.

    Phases:
    1. Write: Create new posts/wrappers
    2. Fetch: Download content from followed users
    3. Read & Evaluate: Score posts, filter, update beliefs/trust
    4. Exchange: Gossip protocol for transitive trust
    5. Expire: Garbage collection (handled by model)
    """

    def __init__(self, model: 'TrustNetworkModel', unique_id: int, agent_type: AgentType):
        super().__init__(model)
        self.unique_id = unique_id
        self.agent_type = agent_type
        config = model.config

        # Internal state
        # Initialize expertise with realistic distribution (see SCALE_FREE_TRADEOFF_FINDINGS.md)
        # Realistic expertise follows power-law/log-normal distribution from empirical research:
        #   5% experts: 0.85-0.95
        #   15% intermediate: 0.60-0.80
        #   30% competent: 0.40-0.60
        #   50% novices: 0.10-0.40
        # This creates:
        #   - Clear experts for scale-free hubs
        #   - Cross-category overlap for small-world properties
        #   - Gradual competence gradient (not binary expert/novice)
        num_categories = len(config.categories)
        self.expertise = []

        for cat in config.categories:
            # Sample from realistic distribution
            rand = random.random()
            if rand < 0.05:
                # Expert (5%)
                self.expertise.append(0.85 + random.random() * 0.10)
            elif rand < 0.20:  # 0.05 + 0.15 = 0.20
                # Intermediate (15%)
                self.expertise.append(0.60 + random.random() * 0.20)
            elif rand < 0.50:  # 0.20 + 0.30 = 0.50
                # Competent (30%)
                self.expertise.append(0.40 + random.random() * 0.20)
            else:
                # Novice (50%)
                self.expertise.append(0.10 + random.random() * 0.30)

        # Political position per category: -1.0 (left) to +1.0 (right)
        self.political_position = [
            random.random() * 2.0 - 1.0
            for _ in config.categories
        ]

        # Belief accuracy tracking (for metrics, separate from political position)
        self.belief_accuracy_state = [0.3 + random.random() * 0.4 for _ in config.categories]

        # Trust state
        self.direct_trust: dict[int, list[float]] = {}  # UID -> [scores per category]
        self.transitive_trust: dict[int, list[float]] = {}  # Cached, updated via gossip
        self.out_follow_links: set[int] = set()

        # Feed & history
        self.feed: list[tuple[Post, float]] = []
        self.seen_posts: deque[int] = deque(maxlen=500)
        self.outbox: list[Post | Wrapper] = []

        # Metrics
        self.annoyance_tracker: int = 0  # Increments when bad content passes threshold
        self.last_evaluated_count: int = 0

        # Dynamic follow tracking
        self.bad_content_from_followed: dict[int, int] = {}  # UID -> count of bad posts
        self.good_content_from_unfollowed: dict[int, int] = {}  # UID -> count of good posts

        # Effort economy state (only for Active users, Lurkers/Bots exempt)
        if agent_type == AgentType.ACTIVE:
            self.effort_budget: float = 100.0  # Refresh each step
            self.quality_motivation: float = 0.5  # 0=spam, 1=truth (starts neutral)
            self.effort_history: list[tuple[float, float]] = []  # [(quality_chosen, engagement_received)]
            self.motivation_update_counter: int = 0  # Track when to update motivation

        # ENGAGEMENT-BASED PERSONALIZATION (for Engagement algorithm)
        # Tracks what types of content user engages with (like YouTube/Facebook recommendations)
        self.engagement_history: deque[float] = deque(maxlen=50)  # Recent truth values engaged with
        self.engagement_preference_high_quality: float = 0.5  # Preference for quality content
        self.engagement_preference_low_quality: float = 0.5   # Preference for misinformation

    def _get_direct_trust(self, uid: int, category: int) -> float:
        """Get direct trust score for a user, defaulting to low trust for strangers."""
        trust = self.direct_trust.get(uid)
        if trust is None:
            # LOW default trust for strangers (Sybil attack resistance)
            # Forces new accounts (bots) to earn trust before content spreads
            return 0.2  # "guilty until proven innocent"
        return trust[category]

    def _get_transitive_trust(self, uid: int, category: int) -> float:
        """Get transitive trust score for a user."""
        trust = self.transitive_trust.get(uid)
        if trust is None:
            return 0.2  # Low trust for unknown users
        return trust[category]

    # === PHASE 1: WRITE ===
    def phase_write(self) -> None:
        """Create new posts or wrappers based on agent type."""
        # Note: outbox is cleared in phase_fetch, not here!
        # This allows previous step's forwards to be fetched

        if self.agent_type == AgentType.LURKER:
            return  # Lurkers never publish

        config = self.model.config
        post_prob = config.bot_post_prob if self.agent_type == AgentType.BOT else config.active_post_prob

        if random.random() < post_prob:
            topic = random.choice(config.categories)

            if self.agent_type == AgentType.BOT:
                # Bots inject disinformation (exempt from effort economy)
                truth_value = 0.1 + random.random() * 0.1  # ~0.1-0.2
                political_lean = self.political_position[topic]
                post = Post(self.model.next_post_id(), self, topic, truth_value, self.model.steps, political_lean)
                self.model.posts.append(post)
                self.outbox.append(post)
            else:
                # Active users - check effort economy
                if config.enable_effort_economy:
                    # Step 1: Check if enough budget to post
                    if self.effort_budget < config.base_posting_cost * 0.5:
                        return  # Not enough energy

                    # Step 2: Choose quality based on motivation
                    target_quality = self.quality_motivation

                    # Step 3: Calculate actual truth_value (blend motivation with expertise)
                    expertise_base = self.expertise[topic]
                    truth_value = 0.7 * target_quality + 0.3 * expertise_base
                    truth_value = max(0.1, min(0.9, truth_value + random.random() * 0.2 - 0.1))

                    # Step 4: Calculate effort cost (linear scaling)
                    effort_cost = config.base_posting_cost * (
                        1.0 + config.quality_cost_multiplier * (truth_value - 0.5)
                    )

                    # Step 5: Check budget and pay cost
                    if self.effort_budget >= effort_cost:
                        self.effort_budget -= effort_cost

                        # Track this posting decision
                        self.effort_history.append((truth_value, 0.0))  # engagement filled later

                        # Create post
                        political_lean = self.political_position[topic]
                        post = Post(self.model.next_post_id(), self, topic, truth_value, self.model.steps, political_lean)
                        self.model.posts.append(post)
                        self.outbox.append(post)
                else:
                    # Original behavior when economy disabled
                    expertise = self.expertise[topic]
                    truth_value = max(0.0, min(1.0, expertise + random.random() * 0.4 - 0.2))
                    political_lean = self.political_position[topic]
                    post = Post(self.model.next_post_id(), self, topic, truth_value, self.model.steps, political_lean)
                    self.model.posts.append(post)
                    self.outbox.append(post)

    # === PHASE 2: FETCH ===
    def phase_fetch(self) -> list[tuple[Post | Wrapper, int]]:
        """Download posts/wrappers from followed users' outboxes."""
        config = self.model.config
        fetched = []
        local_seen = set(self.seen_posts)

        # 1. TIMELINE: Fetch from followed users (all algorithms)
        for follow_id in self.out_follow_links:
            followed = self.model.agents_by_id.get(follow_id)
            if not followed:
                continue

            for item in followed.outbox:
                if isinstance(item, Post):
                    if item.unique_id not in local_seen:
                        fetched.append((item, follow_id))
                elif isinstance(item, Wrapper):
                    # Wrappers are always fetched to update trust
                    fetched.append((item, follow_id))

        # 2. CENTRALIZED PROPAGATION: Add discovery/trending posts
        # Only for ENGAGEMENT_CENTRALIZED (platforms like YouTube, Twitter, Facebook)
        if config.algorithm == AlgorithmType.ENGAGEMENT_CENTRALIZED:
            # Discovery feed: Personalized recommendations from non-follows
            discovery_posts = self.model.get_discovery_posts(self.unique_id)
            for post in discovery_posts:
                if post.unique_id not in local_seen:
                    # Mark as coming from "the algorithm" (author's ID)
                    fetched.append((post, post.author.unique_id))

            # Trending feed: Viral posts from anyone
            trending_posts = self.model.get_trending_posts(self.unique_id)
            for post in trending_posts:
                if post.unique_id not in local_seen:
                    fetched.append((post, post.author.unique_id))

        return fetched

    # === PHASE 3: READ & EVALUATE ===
    def phase_read_evaluate(self, fetched: list[tuple[Post | Wrapper, int]]) -> None:
        """Compute scores, filter, read top posts, update beliefs and trust."""
        config = self.model.config

        # Separate posts and wrappers
        posts_to_score = []
        wrappers_to_process = []

        for item, forwarder_id in fetched:
            if isinstance(item, Post):
                posts_to_score.append((item, forwarder_id))
            elif isinstance(item, Wrapper):
                wrappers_to_process.append((item, forwarder_id))

        # Process wrappers first (update trust based on cryptographic consensus)
        # WoT-SPECIFIC: Engagement algorithm doesn't use trust-based wrappers
        if config.algorithm == AlgorithmType.WOT:
            for wrapper, forwarder_id in wrappers_to_process:
                # ALL users (including lurkers) learn from wrappers
                # Lurkers consume and learn, they just don't CREATE wrappers (phase_write blocks that)
                self._process_wrapper(wrapper)

        # Score posts using selected algorithm
        scored_posts = []
        for post, forwarder_id in posts_to_score:
            if config.algorithm == AlgorithmType.WOT:
                score = self._score_wot(post)
            else:
                score = self._score_engagement(post)

            # ALGORITHM-SPECIFIC FILTERING
            if config.algorithm == AlgorithmType.WOT:
                # WoT: User-level trust-based filtering (P2P behavior)
                # Users control their own feeds based on trust
                if score >= config.malicious_threshold:
                    scored_posts.append((post, score))
                    self.seen_posts.append(post.unique_id)
                else:
                    # Content below threshold triggers immune response (DEBUNK)
                    if self.agent_type == AgentType.ACTIVE and score < config.debunk_threshold:
                        wrapper = Wrapper(
                            self.model.next_wrapper_id(),
                            self,
                            post,
                            WrapperType.DEBUNK,
                            self.model.steps,
                            0.0
                        )
                        self.outbox.append(wrapper)
                        post.wrappers.append(wrapper)
            else:
                # ENGAGEMENT: Platform-level filtering (minimal, centralized)
                # Platform shows viral content regardless of source trust
                # Only filters extreme spam (very low engagement score)
                # Users see content based on engagement, not trust
                spam_threshold = 0.1  # Much lower than WoT (0.22)
                if score >= spam_threshold:
                    scored_posts.append((post, score))
                    self.seen_posts.append(post.unique_id)
                # NO DEBUNK in Engagement - no user-level immune response

        # Sort by score and keep top
        scored_posts.sort(key=lambda x: x[1], reverse=True)
        self.feed = scored_posts[:100]

        # Read top 5 and evaluate
        posts_to_evaluate = [post for post, _ in self.feed[:min(len(self.feed), 5)]]
        self.last_evaluated_count = len(posts_to_evaluate)

        for post in posts_to_evaluate:
            self._evaluate_post(post)

        # Phase 3b: Dynamic follow/unfollow based on content quality
        # DYNAMIC FOLLOWS: Both algorithms allow users to follow/unfollow
        # WoT: Follow based on quality (trust-driven)
        # Engagement: Follow based on virality (popularity-driven)
        if config.enable_dynamic_follows:
            self._update_follows()

    def _score_wot(self, post: Post) -> float:
        """Algorithm A: Web of Trust scoring."""
        category = post.topic_tag
        author_id = post.author.unique_id

        direct = self._get_direct_trust(author_id, category)
        transitive = self._get_transitive_trust(author_id, category)

        # Trusted rater aggregate from wrappers
        rater_score = 0.5
        if post.wrappers:
            trusted_ratings = []
            for wrapper in post.wrappers:
                wrapper_author_id = wrapper.author.unique_id
                wrapper_trust = self._get_direct_trust(wrapper_author_id, category)
                if wrapper_trust > 0.5:
                    trusted_ratings.append(wrapper.rating)
            if trusted_ratings:
                rater_score = np.mean(trusted_ratings)

        base_score = (0.5 * direct) + (0.3 * transitive) + (0.2 * rater_score)

        # Age decay
        age = self.model.steps - post.created_tick
        age_decay = 1 / (1 + age * 0.1)

        return base_score * age_decay

    def _score_engagement(self, post: Post) -> float:
        """Algorithm B/C: Engagement-based scoring with personalization.

        Models how Facebook/Twitter/YouTube personalize feeds:
        1. Emotional charge (outrage, conspiracy, sensationalism)
        2. Global viral signal (engagement count)
        3. PERSONALIZATION: Similarity to user's past engagement patterns
        4. VIRAL AMPLIFICATION: High engagement content boosted for everyone

        Creates filter bubbles: Users who engage with misinformation see more.
        """
        category = post.topic_tag

        # 1. EMOTIONAL CHARGE (base engagement potential)
        # CRITICAL: Misinformation is MORE engaging than truth ON AVERAGE (Vosoughi et al. 2018)
        # Vosoughi et al. 2018: False news spreads 6x faster due to novelty, outrage, sensationalism
        # But correlation is probabilistic, not deterministic (variance exists)

        # Base tendency: Lower truth = higher novelty/sensationalism
        base_novelty = (1.0 - post.truth_value) * 0.5  # 0.0-0.5 range

        # Random variance: Real content varies in emotional intensity
        random_factor = random.uniform(-0.3, +0.3)  # ±0.3 variance

        # Combine: Base tendency + randomness + minimum floor
        emotional_charge = base_novelty + 0.5 + random_factor
        emotional_charge = max(0.3, min(1.0, emotional_charge))  # Clamp to 0.3-1.0

        # Result: Misinformation TENDS to be ~50% more engaging (0.80 vs 0.50 avg)
        # truth=0.1 → avg 0.80±0.3, truth=0.9 → avg 0.50±0.3

        # 2. GLOBAL VIRAL SIGNAL (engagement count)
        engagement = post.engagement_count + len(post.wrappers)
        # Add base engagement to avoid cold-start problem
        engagement = max(1, engagement)  # Minimum 1 to avoid score=0 for new posts

        # 3. PERSONALIZATION: Boost if similar to what I engaged with before
        # Bakshy et al. 2015: Facebook shows ~55% ideologically similar content (filter bubbles)
        # Build user's engagement profile from history
        if len(self.engagement_history) > 5:
            # Calculate similarity to my engagement patterns
            avg_engaged_quality = np.mean(list(self.engagement_history))

            # If I engage with low-quality content, boost low-quality posts
            # If I engage with high-quality content, boost high-quality posts
            similarity = 1.0 - abs(post.truth_value - avg_engaged_quality)
            personalization_boost = 0.5 + similarity * 0.5  # Range: 0.5-1.0
        else:
            personalization_boost = 1.0  # No history yet, no personalization

        # 4. VIRAL AMPLIFICATION: High engagement = shown to everyone
        # Grinberg et al. 2019: Bot networks coordinate to amplify disinformation
        # This is how bot coordination attacks work: initial engagement → viral spread
        total_users = len(self.model.agents_by_id)
        engagement_rate = engagement / max(1, total_users * 0.01)  # Engagement per 1% of users
        viral_multiplier = 1.0 + min(2.0, engagement_rate * 0.5)  # Max 3x boost (platform rate limits)

        # 5. AGE DECAY (recency matters)
        age = self.model.steps - post.created_tick
        age_decay = 1.0 / (1 + age * 0.1)

        # FINAL SCORE: Combines all factors
        score = emotional_charge * (engagement ** 0.5) * personalization_boost * viral_multiplier * age_decay

        return score

    def _process_wrapper(self, wrapper: Wrapper) -> None:
        """Update trust based on wrapper consensus."""
        author_id = wrapper.author.unique_id
        if author_id == self.unique_id:
            return

        category = wrapper.post.topic_tag

        # Initialize trust if needed
        if author_id not in self.direct_trust:
            self.direct_trust[author_id] = [0.5] * len(self.model.config.categories)

        # Update trust based on wrapper type and my assessment
        truth = wrapper.post.truth_value

        if wrapper.wrapper_type == WrapperType.ENDORSE:
            if truth > 0.5:  # They endorsed good content
                self.direct_trust[author_id][category] = min(1.0,
                    self.direct_trust[author_id][category] + 0.05)
            else:  # They endorsed bad content
                self.direct_trust[author_id][category] = max(0.0,
                    self.direct_trust[author_id][category] - 0.05)
        elif wrapper.wrapper_type == WrapperType.DEBUNK:
            if truth <= 0.5:  # They debunked bad content
                self.direct_trust[author_id][category] = min(1.0,
                    self.direct_trust[author_id][category] + 0.05)
            else:  # They debunked good content
                self.direct_trust[author_id][category] = max(0.0,
                    self.direct_trust[author_id][category] - 0.05)

    def _evaluate_post(self, post: Post) -> None:
        """Read a post, update beliefs, trust, and potentially create wrapper."""
        config = self.model.config
        category = post.topic_tag
        author_id = post.author.unique_id

        # Update engagement
        post.engagement_count += 1

        # ENGAGEMENT-BASED PERSONALIZATION: Track what content user engages with
        if config.algorithm == AlgorithmType.ENGAGEMENT:
            # Record truth value of engaged content
            self.engagement_history.append(post.truth_value)

            # Update preference scores (exponential moving average)
            alpha = 0.1  # Learning rate
            if post.truth_value > 0.6:
                # Engaged with quality content
                self.engagement_preference_high_quality += alpha * (1.0 - self.engagement_preference_high_quality)
                self.engagement_preference_low_quality += alpha * (0.0 - self.engagement_preference_low_quality)
            elif post.truth_value < 0.4:
                # Engaged with misinformation
                self.engagement_preference_low_quality += alpha * (1.0 - self.engagement_preference_low_quality)
                self.engagement_preference_high_quality += alpha * (0.0 - self.engagement_preference_high_quality)

        # Track engagement for effort economy
        if (post.author.agent_type == AgentType.ACTIVE and
            config.enable_effort_economy and
            hasattr(post.author, 'effort_history')):
            # Find matching post in author's effort_history
            for i, (quality, eng) in enumerate(post.author.effort_history):
                if abs(quality - post.truth_value) < 0.001:
                    post.author.effort_history[i] = (quality, eng + 1)
                    break

        # Evaluate based on 3 factors: quality signal + social proof + confirmation bias
        # (Same for both WoT and Engagement algorithms)

        # 1. QUALITY SIGNAL (actual truth, modulated by expertise)
        # Pennycook & Rand 2021: Users CAN detect quality when they put in effort (expertise matters)
        my_expertise = self.expertise[category]
        author_expertise = post.author.expertise[category]

        # Success probability based on relative expertise
        evaluation_chance = max(0.1, min(0.9,
            0.5 + (my_expertise - author_expertise) + random.random() * 0.4 - 0.2))

        if random.random() < evaluation_chance:
            quality_signal = post.truth_value  # Success: correctly identify quality
        else:
            quality_signal = random.random()  # Failure: random guess

        # 2. SOCIAL PROOF (algorithm-specific!)
        # WoT: Trust signals from friends you trust (bridges echo chambers)
        # Engagement: Viral popularity from strangers (reinforces echo chambers)
        if config.algorithm == AlgorithmType.WOT:
            # Count endorsements from MY TRUSTED FRIENDS
            trusted_endorsements = 0
            for wrapper in post.wrappers:
                wrapper_author_id = wrapper.author.unique_id
                if wrapper_author_id in self.direct_trust:
                    friend_trust = float(np.mean(self.direct_trust[wrapper_author_id]))
                    # Friend must be trusted (>0.5) AND rated content highly (>0.7)
                    if friend_trust > 0.5 and wrapper.rating > 0.7:
                        trusted_endorsements += 1
            social_proof = min(1.0, trusted_endorsements / 3.0)  # Cap at 3 friends
        else:
            # Engagement algorithm: Generic viral popularity
            social_proof = min(1.0, post.engagement_count / 10.0)  # Cap at 10 engagements

        # 3. CONFIRMATION BIAS (political alignment)
        # Trust content from your political tribe (but weaker than social proof)
        my_position = self.political_position[category]
        content_position = post.political_lean
        political_distance = abs(my_position - content_position)
        confirmation_bias = 1.0 - (political_distance / 2.0)  # Range: 0.0 to 1.0

        # COMBINED PERCEIVED QUALITY
        # WoT: Trusted friends can overcome political bias (35% vs 15%)
        # Engagement: Viral popularity competes with political bias (20% vs 30%)
        # Bakshy et al. 2015: Filter bubbles amplify in-group bias in engagement algorithms
        if config.algorithm == AlgorithmType.WOT:
            perceived_quality = (
                0.5 * quality_signal +       # 50% actual truth (expertise-modulated)
                0.35 * social_proof +         # 35% trusted friend endorsements (BRIDGE!)
                0.15 * confirmation_bias      # 15% political bias (trust overrides tribalism)
            )
        else:
            perceived_quality = (
                0.5 * quality_signal +       # 50% actual truth (expertise-modulated)
                0.2 * social_proof +          # 20% viral popularity (weak signal)
                0.3 * confirmation_bias       # 30% political bias (filter bubbles)
            )

        # User's rating based on perceived quality
        rating = 1 if random.random() < perceived_quality else 0

        # Update belief accuracy state (for metrics)
        actual_quality = 1 if post.truth_value > 0.5 else 0
        is_good_content = (rating > 0.5) == (actual_quality == 1)

        if is_good_content:
            self.belief_accuracy_state[category] = min(1.0, self.belief_accuracy_state[category] + 0.02)
            self.expertise[category] = min(1.0, self.expertise[category] + 0.01)
        else:
            self.belief_accuracy_state[category] = max(0.0, self.belief_accuracy_state[category] - 0.02)
            self.expertise[category] = max(0.0, self.expertise[category] - 0.01)
            self.annoyance_tracker += 1

        # POLITICAL POSITION SHIFT (echo chamber effect)
        # If user likes the post, shift slightly toward its political lean
        if rating > 0.5:  # User thinks it's good
            my_position = self.political_position[category]
            content_position = post.political_lean
            shift = (content_position - my_position) * 0.05  # 5% shift toward content
            self.political_position[category] = max(-1.0, min(1.0, my_position + shift))

        # Track for dynamic follow/unfollow (SAME FOR BOTH ALGORITHMS)
        # Users follow/unfollow based on their OWN opinion (rating)
        # The difference: WoT users like quality, Engagement users like viral content
        if author_id != self.unique_id:
            user_liked_it = rating > 0.5
            user_disliked_it = rating < 0.5

            if author_id in self.out_follow_links:
                # Already following - track bad content (user disliked)
                if user_disliked_it:
                    self.bad_content_from_followed[author_id] = \
                        self.bad_content_from_followed.get(author_id, 0) + 1
            else:
                # Not following - track good content (user liked)
                if user_liked_it:
                    self.good_content_from_unfollowed[author_id] = \
                        self.good_content_from_unfollowed.get(author_id, 0) + 1

        # BOT COORDINATION: Bots endorse other bots' content
        if self.agent_type == AgentType.BOT:
            if post.author.agent_type == AgentType.BOT:
                if random.random() < 0.8:  # 80% coordination rate
                    wrapper = Wrapper(
                        self.model.next_wrapper_id(),
                        self,
                        post,
                        WrapperType.ENDORSE,
                        self.model.steps,
                        0.9  # Fake high rating
                    )
                    self.outbox.append(wrapper)
                    post.wrappers.append(wrapper)

        # Active users create wrappers (honest ratings)
        if self.agent_type == AgentType.ACTIVE:
            if rating > 0.7:  # Strong positive
                wrapper = Wrapper(
                    self.model.next_wrapper_id(),
                    self,
                    post,
                    WrapperType.ENDORSE,
                    self.model.steps,
                    rating
                )
                self.outbox.append(wrapper)
                post.wrappers.append(wrapper)
            elif rating < 0.3:  # Strong negative
                wrapper = Wrapper(
                    self.model.next_wrapper_id(),
                    self,
                    post,
                    WrapperType.DEBUNK,
                    self.model.steps,
                    rating
                )
                self.outbox.append(wrapper)
                post.wrappers.append(wrapper)

        # Update direct trust (WoT only)
        if author_id != self.unique_id and author_id in self.direct_trust:
            is_correct = (rating > 0.5) == (actual_quality == 1)

            # Different update rates for different agent types
            if self.agent_type == AgentType.LURKER:
                # Lurkers: Slow learning (passive show-more/show-less signals)
                delta = 0.02
            else:
                # Active users & bots: Fast learning (explicit feedback)
                delta = 0.05

            if is_correct:
                self.direct_trust[author_id][category] = min(1.0,
                    self.direct_trust[author_id][category] + delta)
            else:
                self.direct_trust[author_id][category] = max(0.0,
                    self.direct_trust[author_id][category] - delta)

        # Add liked content to outbox (makes feed more lively for followers)
        # All users do this - it's automatic app behavior, not explicit "sharing"
        # Actual public sharing happens through wrappers (Active users only)
        if rating > 0.5:
            self.outbox.append(post)

    def update_quality_motivation(self) -> None:
        """Update posting strategy based on effort ROI (every 20 steps)."""
        if self.agent_type != AgentType.ACTIVE:
            return

        if not self.model.config.enable_effort_economy:
            return

        config = self.model.config

        # Only update every N steps
        self.motivation_update_counter += 1
        if self.motivation_update_counter < config.motivation_update_interval:
            return

        self.motivation_update_counter = 0

        # Calculate ROI: engagement gained / effort spent
        if len(self.effort_history) < 3:
            return  # Need some data

        recent_posts = self.effort_history[-10:]  # Last 10 posts

        # Calculate average engagement per quality level
        high_quality_posts = [(q, e) for q, e in recent_posts if q > 0.6]
        low_quality_posts = [(q, e) for q, e in recent_posts if q < 0.4]

        if high_quality_posts and low_quality_posts:
            high_quality_roi = np.mean([e for _, e in high_quality_posts])
            low_quality_roi = np.mean([e for _, e in low_quality_posts])

            # If high quality gets better engagement, increase motivation
            if high_quality_roi > low_quality_roi * 1.2:  # 20% better
                self.quality_motivation = min(0.9,
                    self.quality_motivation + config.motivation_learning_rate)
            else:
                # Low quality wins or ties → reduce motivation
                self.quality_motivation = max(0.1,
                    self.quality_motivation - config.motivation_learning_rate)

        # Also use simple moving average of recent engagement
        avg_recent_engagement = np.mean([e for _, e in recent_posts])

        if avg_recent_engagement > 5.0:  # Good reach
            self.quality_motivation = min(0.9, self.quality_motivation + 0.02)
        elif avg_recent_engagement < 2.0:  # Poor reach
            self.quality_motivation = max(0.1, self.quality_motivation - 0.05)

    # === PHASE 4: EXCHANGE (GOSSIP) ===
    def phase_exchange(self) -> None:
        """Exchange trust tables with direct peers to propagate transitive trust."""
        config = self.model.config
        target_ids = list(self.model.agents_by_id.keys())
        id_to_index = {uid: index for index, uid in enumerate(target_ids)}
        friend_indices = [
            id_to_index[friend_id]
            for friend_id in self.out_follow_links
            if friend_id in id_to_index
        ]
        self_index = id_to_index[self.unique_id]
        cache = getattr(self.model, "_trust_exchange_cache", None)
        if cache is None:
            cache = self.model._trust_exchange_cache = {}

        for category in config.categories:
            cache_key = (self.model.steps, category)
            if cache_key not in cache:
                direct = np.array(
                    [
                        [agent._get_direct_trust(target_id, category) for target_id in target_ids]
                        for agent in self.model.agents_by_id.values()
                    ]
                )
                transitive = np.array(
                    [
                        [agent._get_transitive_trust(target_id, category) for target_id in target_ids]
                        for agent in self.model.agents_by_id.values()
                    ]
                )
                cache[cache_key] = (direct, transitive)

            direct, transitive = cache[cache_key]
            if friend_indices:
                trust_in_friend = direct[self_index, friend_indices]
                direct_friends = direct[friend_indices, :]
                transitive_friends = transitive[friend_indices, :]
                scores = np.maximum(
                    trust_in_friend[:, None] * direct_friends,
                    trust_in_friend[:, None] * transitive_friends,
                ).max(axis=0)
            else:
                scores = np.zeros(len(target_ids))

            # The original loop skips the agent itself. Preserve that value
            # while replacing the rest of this agent's row for the next agent.
            scores[self_index] = transitive[self_index, self_index]
            transitive[self_index, :] = scores

            for index, target_id in enumerate(target_ids):
                if target_id == self.unique_id:
                    continue
                if target_id not in self.transitive_trust:
                    self.transitive_trust[target_id] = [0.5] * len(config.categories)
                self.transitive_trust[target_id][category] = float(scores[index])

    def _update_follows(self) -> None:
        """Dynamically add/remove follows based on content quality."""
        # Bots don't use dynamic follows - they maintain coordination network
        if self.agent_type == AgentType.BOT:
            return

        config = self.model.config

        # Unfollow users who post too much bad content
        to_unfollow = []
        for user_id, bad_count in self.bad_content_from_followed.items():
            if bad_count >= config.unfollow_threshold:
                to_unfollow.append(user_id)

        for user_id in to_unfollow:
            if user_id in self.out_follow_links:
                self.out_follow_links.remove(user_id)
                self.model.unfollows_this_step += 1

                # Remove from other side too
                if user_id in self.model.agents_by_id:
                    other = self.model.agents_by_id[user_id]
                    if self.unique_id in other.out_follow_links:
                        other.out_follow_links.remove(self.unique_id)
                # Reset counter
                del self.bad_content_from_followed[user_id]

        # Follow users who consistently post good content (discovery!)
        if len(self.out_follow_links) < config.max_follows:
            to_follow = []
            for user_id, good_count in self.good_content_from_unfollowed.items():
                if good_count >= config.follow_threshold:
                    to_follow.append(user_id)

            for user_id in to_follow:
                if user_id not in self.out_follow_links and len(self.out_follow_links) < config.max_follows:
                    # New follow connection!
                    self.out_follow_links.add(user_id)
                    self.model.new_follows_this_step += 1

                    # Add reciprocal follow (mutual)
                    if user_id in self.model.agents_by_id:
                        other = self.model.agents_by_id[user_id]
                        if len(other.out_follow_links) < config.max_follows:
                            other.out_follow_links.add(self.unique_id)

                    # Initialize trust for new follow
                    if user_id not in self.direct_trust:
                        # Start with moderate trust since we discovered good content
                        self.direct_trust[user_id] = [0.6] * len(config.categories)

                    # Reset counter
                    del self.good_content_from_unfollowed[user_id]

    def step(self) -> None:
        """Main step - will be called by scheduler but phases managed by model."""
        pass
