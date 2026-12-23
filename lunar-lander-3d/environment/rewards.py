
from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    # Reward weights
    distance_scale: float = 1.0
    velocity_weight: float = 0.05
    orientation_weight: float = 0.5
    angular_velocity_weight: float = 0.02
    thrust_penalty: float = 0.01

    # Terminal rewards
    success_reward: float = 100.0
    crash_penalty: float = -100.0
    out_of_bounds_penalty: float = -100.0


class RewardCalculator:

    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self.previous_distance = None

    def reset(self, initial_position, target_position):
        """Initialize reward tracking for a new episode."""

        self.previous_distance = float(
            np.linalg.norm(target_position - initial_position)
        )

    def calculate(
        self,
        position: np.ndarray,
        target_position: np.ndarray,
        linear_velocity: np.ndarray,
        angular_velocity: np.ndarray,
        tilt_angle: float,
        action: int,
        is_success: bool = False,
        is_crash: bool = False,
        is_out_of_bounds: bool = False,
    ) -> float:

        config = self.config

        # 1. Distance progress reward
        current_distance = float(
            np.linalg.norm(target_position - position)
        )

        distance_reward = (
            self.previous_distance - current_distance
        ) * config.distance_scale

        self.previous_distance = current_distance

        # 2. Velocity penalty
        velocity_penalty = (
            config.velocity_weight
            * np.linalg.norm(linear_velocity)
        )

        # 3. Orientation penalty
        orientation_penalty = (
            config.orientation_weight * abs(tilt_angle)
        )

        # 4. Angular velocity penalty
        angular_velocity_penalty = (
            config.angular_velocity_weight
            * np.linalg.norm(angular_velocity)
        )

        # 5. Thrust usage penalty
        thrust_penalty = (
            config.thrust_penalty if action != 0 else 0.0
        )

        reward = (
            distance_reward
            - velocity_penalty
            - orientation_penalty
            - angular_velocity_penalty
            - thrust_penalty
        )

        # 6. Terminal rewards
        if is_success:
            reward += config.success_reward

        elif is_crash:
            reward += config.crash_penalty

        elif is_out_of_bounds:
            reward += config.out_of_bounds_penalty

        return float(reward)
