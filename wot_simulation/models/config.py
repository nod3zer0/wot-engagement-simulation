"""Configuration dataclass and enums for WoT simulation."""

from dataclasses import dataclass
from enum import Enum


class AgentType(Enum):
    """User agent types in the simulation."""
    LURKER = "lurker"
    ACTIVE = "active"
    BOT = "bot"


class WrapperType(Enum):
    """Types of cryptographic wrappers for public ratings."""
    ENDORSE = "endorse"
    DEBUNK = "debunk"


class AlgorithmType(Enum):
    """Content ranking algorithms."""
    WOT = "web_of_trust"  # Algorithm A: P2P trust-based
    ENGAGEMENT = "engagement"  # Algorithm B: Engagement-based (P2P propagation)
    ENGAGEMENT_CENTRALIZED = "engagement_centralized"  # Algorithm C: Centralized with discovery/trending


@dataclass
class ModelConfig:
    """Configuration for the WoT simulation.

    Parameters calibrated against empirical research (see MODEL_VALIDATION.md):
    - Agent ratios: Nielsen 2006 (90-9-1 rule)
    - Network structure: Dunbar 1992, Barabási & Albert 1999
    - Posting rates: Twitter 2020 study (assuming 1 step = 1 hour)
    - Trust mechanics: Pennycook & Rand 2021
    - Content quality: Vosoughi et al. 2018, Grinberg et al. 2019
    """
    num_users: int = 500  # Was 100 - increased for emergent community effects

    # Agent type distribution (Nielsen 2006: 90-9-1 rule for participation inequality)
    # "90% lurk, 9% contribute, 1% create" - adjusted to 87-11-2 to include bots
    lurker_ratio: float = 0.87  # Passive consumers only
    active_ratio: float = 0.11  # Create posts and wrappers
    bot_ratio: float = 0.02     # Grinberg et al. 2019: ~2% active coordinated bot accounts

    # Network structure (Barabási & Albert 1999: scale-free networks; Dunbar 1992: social circles)
    min_degree: int = 3  # Dunbar's number / 50 ~ 3 (core inner circle size)
    categories: tuple[int, ...] = tuple(range(10))  # 10 categories for specialization
    seed: int = 42

    # Network initialization
    initial_clustering: str = "random"  # "random" (recommended) or "belief" (pre-assigned echo chambers)
    # Bakshy et al. 2015: Facebook shows 55% ideologically similar content (homophily ~0.5-0.6)
    homophily_bias: float = 0.55  # Political similarity preference in initial connections

    # Posting probabilities (assuming 1 step = 1 hour)
    active_post_prob: float = 0.30  # Was 0.15 - yields ~7 posts/day for power users
    bot_post_prob: float = 0.16  # Was 0.60 - yields ~4 posts/day for active bots

    # Trust & scoring
    malicious_threshold: float = 0.22
    debunk_threshold: float = 0.3
    algorithm: AlgorithmType = AlgorithmType.WOT

    # Centralized platform features (for ENGAGEMENT_CENTRALIZED)
    discovery_pool_size: int = 10  # Number of recommended posts from non-follows
    trending_pool_size: int = 5   # Number of viral posts shown to everyone
    viral_engagement_threshold: int = 20  # Min engagement to be "trending"

    # Dynamic network adaptation
    enable_dynamic_follows: bool = True
    # Pennycook & Rand 2021: Asymmetric trust updates (faster adoption from positive evidence)
    unfollow_threshold: int = 5  # Slower to abandon relationships (need more bad evidence)
    follow_threshold: int = 3    # Faster to adopt quality sources (need less good evidence)
    max_follows: int = 150  # Dunbar 1992: ~150 stable social relationships limit

    # Community detection
    community_method: str = "structural"  # "structural" or "belief"

    # Lifecycle
    post_ttl: int = 240
    max_posts: int = 600
    cold_post_ttl: int = 60

    # Effort economy parameters
    enable_effort_economy: bool = True  # Toggle feature on/off
    effort_budget_per_step: float = 100.0  # Energy pool refresh
    base_posting_cost: float = 20.0  # Cost for truth=0.5 post
    quality_cost_multiplier: float = 10.0  # Was 2.0 - quality costs 10x spam (real ratio: 50x)

    # Learning parameters
    motivation_update_interval: int = 20  # Update strategy every N steps
    motivation_learning_rate: float = 0.1  # How fast to adapt (0.1 = 10% adjustment)
