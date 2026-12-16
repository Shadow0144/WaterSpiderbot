"""Deep Actor-Critic policy functionality."""

from .parallel_policy_trainer import ParallelPolicyTrainer
from .policy.locomotion_policy import LocomotionPolicy
from .series_policy_trainer import SeriesPolicyTrainer

__all__ = [
    'LocomotionPolicy',
    'ParallelPolicyTrainer',
    'SeriesPolicyTrainer'
]
