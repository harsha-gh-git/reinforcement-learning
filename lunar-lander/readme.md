
# LunarLander-v3: Deep Q-Network (DQN)

This project implements a Deep Q-Network (DQN) agent to solve the Gymnasium LunarLander-v3 environment using PyTorch.

The agent is trained using experience replay, a target network, and an epsilon-greedy exploration strategy with exponential decay.

## Model Evaluation

The following visualization shows the trained agent across 10 evaluation episodes.

![LunarLander DQN Evaluation](./assets/videos/test/lunarlander_comparison.gif)

## Training Configuration

| Parameter | Value |
|:---|---:|
| Learning Rate | 0.001 |
| Discount Factor (γ) | 0.99 |
| Network Sync Rate | 32 |
| Replay Memory Size | 100,000 |
| Mini-Batch Size | 128 |
| Initial Epsilon | 1.0 |
| Minimum Epsilon | 0.02 |
| Epsilon Decay Start | 300 |
| Epsilon Decay End | 1,500 |
| Training Episodes | 2,000 |

## Training Performance

<table>
  <tr>
    <td align="center">
      <strong>Episode Reward</strong><br>
      Cumulative reward obtained during each training episode.<br><br>
      <img src="./assets/episode_reward.png" alt="Episode Reward">
    </td>
    <td align="center">
      <strong>Episode Length</strong><br>
      Number of environment steps per training episode.<br><br>
      <img src="./assets/episode_length.png" alt="Episode Length">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Epsilon Decay</strong><br>
      Exploration rate throughout the training process.<br><br>
      <img src="./assets/epsilon_history.png" alt="Epsilon History">
    </td>
    <td align="center">
      <strong>Training Duration</strong><br>
      Total training execution time.<br><br>
      <img src="./assets/time_taken.png" alt="Training Time">
    </td>
  </tr>
</table>

## Implementation Details

The DQN implementation incorporates the following components:

- **Q-Network:** Neural network that estimates action-value functions.
- **Experience Replay:** Stores and samples transitions for training.
- **Target Network:** Provides stable target Q-value estimates.
- **Epsilon-Greedy Policy:** Controls the exploration-exploitation trade-off.
- **Exponential Epsilon Decay:** Gradually reduces exploration during training.

## Technology Stack

| Technology | Purpose |
|:---|:---|
| Python | Implementation |
| PyTorch | Neural network and optimization |
| Gymnasium | Reinforcement learning environment |
| NumPy | Numerical operations |
| Matplotlib / Plotly | Visualization |
| MLflow | Experiment tracking |

## Model Artifact

The trained model is saved as a PyTorch state dictionary:

```python
torch.save(policy_dqn.state_dict(), "./assets/lunar_dql.pt")
```

---

**Environment:** Gymnasium LunarLander-v3  
**Algorithm:** Deep Q-Network (DQN)  
**Framework:** PyTorch
