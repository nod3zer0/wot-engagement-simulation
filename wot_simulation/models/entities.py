"""Data entities for posts and wrappers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import WrapperType


class Wrapper:
    """Cryptographic wrapper for public ratings (Endorse/Debunk)."""

    def __init__(self, unique_id: int, author, post, wrapper_type: 'WrapperType',
                 created_tick: int, rating: float):
        self.unique_id = unique_id
        self.author = author  # User agent
        self.post = post  # Post being rated
        self.wrapper_type = wrapper_type  # ENDORSE or DEBUNK
        self.created_tick = created_tick
        self.rating = rating  # Author's assessment (0.0-1.0)


class Post:
    """Content entity with truth value and wrappers."""

    def __init__(self, unique_id: int, author, topic_tag: int, truth_value: float,
                 created_tick: int, political_lean: float = 0.0):
        self.unique_id = unique_id
        self.author = author  # User agent who created this post
        self.topic_tag = topic_tag  # Category/topic of post
        self.truth_value = truth_value  # Ground truth quality (0.0-1.0)
        self.created_tick = created_tick  # When post was created
        self.political_lean = political_lean  # -1.0 (left) to +1.0 (right), from author
        self.wrappers: list[Wrapper] = []  # Public endorsements/debunks
        self.engagement_count: int = 0  # For engagement-based algorithms
