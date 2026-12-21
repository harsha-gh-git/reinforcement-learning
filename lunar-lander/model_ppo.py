
import torch
from torch import nn
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
import mlflow


class Actor(nn.Module):
    def __init__(self, num_state_size, num_action_size):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(num_state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_action_size)
        )

    def forward(self, x):
        return self.actor(x)


class Critic(nn.Module):
    def __init__(self, num_state_size):
        super().__init__()

        self.critic = nn.Sequential(
            nn.Linear(num_state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.critic(x)

class LunarLanderPPO:

    def __init__(
        self,
        rollout_size=1024,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        epochs=10,
        minibatch_size=64,
        value_coef=0.5,
        entropy_coef=0.01
    ):

        self.rollout_size = rollout_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        self.device = torch.device(
            "mps" if torch.cuda.is_available() else "cpu"
        )

        self.observation = None
        self.actor = None
        self.critic = None
        self.optimizer = None

        self.update_count = 0

    def state_to_input(self, state):

        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

        low = torch.as_tensor(
            self.observation.low,
            dtype=torch.float32,
            device=self.device
        )

        high = torch.as_tensor(
            self.observation.high,
            dtype=torch.float32,
            device=self.device
        )

        normalized = 2 * (state - low) / (high - low) - 1

        return torch.clamp(normalized, -1, 1)

    def select_action(self, state):

        state_tensor = self.state_to_input(state)

        with torch.no_grad():

            logits = self.actor(state_tensor)

            distribution = Categorical(logits=logits)

            action = distribution.sample()

            log_prob = distribution.log_prob(action)

            value = self.critic(state_tensor).squeeze(-1)

        return (
            action.item(),
            log_prob.item(),
            value.item()
        )

    def compute_gae(self, rewards, values, next_values,
                    terminated, episode_ends):

        advantages = []
        gae = 0.0

        for t in reversed(range(len(rewards))):

            delta = (
                rewards[t]
                + self.gamma * next_values[t] * (1 - terminated[t])
                - values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * (1 - episode_ends[t])
                * gae
            )

            advantages.insert(0, gae)

        advantages = torch.tensor(
            advantages,
            dtype=torch.float32,
            device=self.device
        )

        returns = advantages + torch.tensor(
            values,
            dtype=torch.float32,
            device=self.device
        )

        return advantages, returns

    def update(self, rollout):

        states = torch.stack(rollout["states"])

        actions = torch.tensor(
            rollout["actions"],
            dtype=torch.long,
            device=self.device
        )

        old_log_probs = torch.tensor(
            rollout["log_probs"],
            dtype=torch.float32,
            device=self.device
        )

        advantages, returns = self.compute_gae(
            rollout["rewards"],
            rollout["values"],
            rollout["next_values"],
            rollout["terminated"],
            rollout["episode_ends"]
        )

        # Normalize advantages for training stability.

        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        minibatch_count = 0

        batch_size = len(states)

        for _ in range(self.epochs):

            indices = torch.randperm(
                batch_size,
                device=self.device
            )

            for start in range(0, batch_size, self.minibatch_size):

                batch_indices = indices[
                    start:start + self.minibatch_size
                ]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]

                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Actor forward pass

                logits = self.actor(batch_states)

                distribution = Categorical(logits=logits)

                new_log_probs = distribution.log_prob(batch_actions)

                entropy = distribution.entropy().mean()

                # PPO probability ratio

                ratio = torch.exp(
                    new_log_probs - batch_old_log_probs
                )

                # Clipped surrogate objective

                surrogate_1 = ratio * batch_advantages

                surrogate_2 = torch.clamp(
                    ratio,
                    1 - self.clip_epsilon,
                    1 + self.clip_epsilon
                ) * batch_advantages

                policy_loss = -torch.min(
                    surrogate_1,
                    surrogate_2
                ).mean()

                # Critic loss

                predicted_values = self.critic(
                    batch_states
                ).squeeze(-1)

                value_loss = nn.functional.mse_loss(
                    predicted_values,
                    batch_returns
                )

                # Combined objective

                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters())
                    + list(self.critic.parameters()),
                    max_norm=0.5
                )

                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()

                minibatch_count += 1

        self.update_count += 1

        return {
            "policy_loss": total_policy_loss / minibatch_count,
            "value_loss": total_value_loss / minibatch_count,
            "entropy": total_entropy / minibatch_count
        }

    def train(self, episodes=2000):

        env = gym.make(
            "LunarLander-v3",
            continuous=False,
            render_mode="rgb_array"
        )

        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = gym.wrappers.RecordVideo(
            env,
            video_folder="./assets/videos",
            episode_trigger=lambda episode: episode % 100 == 0
        )

        self.observation = env.observation_space

        num_state_size = self.observation.shape[0]
        num_action_size = env.action_space.n

        self.actor = Actor(
            num_state_size,
            num_action_size
        ).to(self.device)

        self.critic = Critic(
            num_state_size
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters())
            + list(self.critic.parameters()),
            lr=self.learning_rate
        )

        params = {
            "learning_rate": self.learning_rate,
            "rollout_size": self.rollout_size,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_epsilon": self.clip_epsilon,
            "epochs": self.epochs,
            "minibatch_size": self.minibatch_size,
            "episodes": episodes
        }

        rollout = {
            "states": [],
            "actions": [],
            "log_probs": [],
            "rewards": [],
            "values": [],
            "next_values": [],
            "terminated": [],
            "episode_ends": []
        }

        episode_rewards = []
        episode_lengths = []

        try:

            with mlflow.start_run(
                run_name="PPO_Training",
                log_system_metrics=True
            ):

                mlflow.log_params(params)

                for episode in range(episodes):

                    state, info = env.reset()

                    terminated = False
                    truncated = False

                    episode_reward = 0
                    step_count = 0

                    while not (terminated or truncated):

                        action, log_prob, value = self.select_action(
                            state
                        )

                        next_state, reward, terminated, truncated, info = (
                            env.step(action)
                        )

                        # Bootstrap value of next state.
                        # A true termination has no future value.

                        with torch.no_grad():

                            next_state_tensor = self.state_to_input(
                                next_state
                            )

                            next_value = self.critic(
                                next_state_tensor
                            ).item()

                        rollout["states"].append(
                            self.state_to_input(state)
                        )

                        rollout["actions"].append(action)
                        rollout["log_probs"].append(log_prob)
                        rollout["rewards"].append(reward)
                        rollout["values"].append(value)
                        rollout["next_values"].append(next_value)

                        rollout["terminated"].append(
                            float(terminated)
                        )

                        rollout["episode_ends"].append(
                            float(terminated or truncated)
                        )

                        state = next_state

                        episode_reward += reward
                        step_count += 1

                        # Update after collecting enough transitions.

                        if len(rollout["states"]) >= self.rollout_size:

                            metrics = self.update(rollout)

                            mlflow.log_metrics(
                                metrics,
                                step=self.update_count
                            )

                            rollout = {
                                "states": [],
                                "actions": [],
                                "log_probs": [],
                                "rewards": [],
                                "values": [],
                                "next_values": [],
                                "terminated": [],
                                "episode_ends": []
                            }

                    episode_rewards.append(episode_reward)
                    episode_lengths.append(step_count)

                    mlflow.log_metrics(
                        {
                            "episode_reward": episode_reward,
                            "episode_length": step_count
                        },
                        step=episode + 1
                    )

                    if (episode + 1) % 10 == 0:

                        avg_reward = np.mean(
                            episode_rewards[-10:]
                        )

                        avg_length = np.mean(
                            episode_lengths[-10:]
                        )

                        print(
                            f"Episode: {episode + 1} | "
                            f"Reward: {episode_reward:.2f} | "
                            f"Average Reward (10): {avg_reward:.2f} | "
                            f"Average Length: {avg_length:.2f}"
                        )

                # Train on remaining rollout transitions.

                if len(rollout["states"]) > 0:

                    metrics = self.update(rollout)

                    mlflow.log_metrics(
                        metrics,
                        step=self.update_count
                    )

                torch.save(
                    self.actor.state_dict(),
                    "./assets/actor.pt"
                )

                torch.save(
                    self.critic.state_dict(),
                    "./assets/critic.pt"
                )

                mlflow.log_artifact("./assets/actor.pt")
                mlflow.log_artifact("./assets/critic.pt")

        finally:
            env.close()


    def test(self, episodes=10):

        env = gym.make(
            "LunarLander-v3",
            continuous=False,
            render_mode="rgb_array"
        )

        env = gym.wrappers.RecordVideo(
            env,
            video_folder="./assets/videos/test",
            episode_trigger=lambda episode: True
        )

        self.observation = env.observation_space

        self.actor = Actor(
            self.observation.shape[0],
            env.action_space.n
        ).to(self.device)

        self.actor.load_state_dict(
            torch.load(
                "./assets/actor.pt",
                map_location=self.device,
                weights_only=True
            )
        )

        self.actor.eval()

        rewards = []

        try:
            for episode in range(episodes):

                state, info = env.reset()

                terminated = False
                truncated = False
                episode_reward = 0

                while not (terminated or truncated):

                    state_tensor = self.state_to_input(state)

                    with torch.inference_mode():

                        logits = self.actor(state_tensor)

                        action = torch.argmax(logits).item()

                    state, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    episode_reward += reward

                rewards.append(episode_reward)

                print(
                    f"Episode: {episode + 1} | "
                    f"Reward: {episode_reward:.2f}"
                )

        finally:
            env.close()

        print(f"Average Reward: {np.mean(rewards):.2f}")

        return rewards


mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("LunarLander-PPO")

ppo = LunarLanderPPO(
    rollout_size=1024,
    learning_rate=3e-4,
    epochs=10
)

# ppo.train(episodes=3000)

ppo = LunarLanderPPO()
ppo.test(episodes=10)
