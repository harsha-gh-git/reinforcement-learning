from torch import nn
import torch
from collections import deque
import random
import gymnasium as gym
import numpy as np
import argparse
import mlflow


mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("LunarLander-DQL")


class DQN(nn.Module):
    def __init__(self,num_state_size,num_action_size,**kwargs):
        super().__init__()
        self.model=nn.Sequential(
            nn.Linear(num_state_size,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,num_action_size)
        )

    def forward(self,x):
        return self.model(x)


class ReplayMemory():
    def __init__(self,maxLen):
        self.memory=deque([],maxlen=maxLen)

    def sample(self,sample_size):
        return random.sample(self.memory,sample_size)

    def append(self,transition):
        self.memory.append(transition)

    def __len__(self):
        return len(self.memory)



class LunarLanderDQL():

    loss_fn = nn.SmoothL1Loss()
    optimizer=None

    num_state_size=0
    num_action_size=0
    observation=None

    loss_history=[]

    epsilon_start = 1.0
    epsilon_min = 0.02
    decay_start = 300
    decay_end = 1500


    def __init__(self,learning_rate,discount_factor,network_sync_steps,replay_memory_size,mini_batch_size,seed):
        self.learning_rate=learning_rate
        self.discount_factor=discount_factor
        self.network_sync_steps=network_sync_steps
        self.replay_memory_size=replay_memory_size
        self.mini_batch_size=mini_batch_size
        self.seed=seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


        self.device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")


    def get_epsilon(self,episode):

        if episode >= self.decay_start:
            progress = min(
                (episode - self.decay_start) / (self.decay_end - self.decay_start),
                1.0
            )

            epsilon = self.epsilon_start - progress * (
                self.epsilon_start - self.epsilon_min
            )

            return epsilon
        else:
            return self.epsilon_start


    def train(self,episodes,render=False):

        env=gym.make('LunarLander-v3',
             continuous=False,
             render_mode="rgb_array"
            )

        env=gym.wrappers.RecordEpisodeStatistics(env)
        env=gym.wrappers.RecordVideo(
            env,
            video_folder="./assets/videos",
            episode_trigger=lambda episode: episode % 100 == 0
        )

        self.observation=env.observation_space
        num_state_size=env.observation_space.shape[0]
        num_action_size=env.action_space.n

        epsilon=1
        memory=ReplayMemory(self.replay_memory_size)

        policy_dqn=DQN(num_state_size,num_action_size).to(self.device)
        target_dqn=DQN(num_state_size,num_action_size).to(self.device)

        target_dqn.load_state_dict(policy_dqn.state_dict())

        self.optimizer=torch.optim.Adam(policy_dqn.parameters(),lr=self.learning_rate)


        params={
            "learning_rate":self.learning_rate,
            "discount_factor":self.discount_factor,
            "network_sync_rate":self.network_sync_steps,
            "replay_memory_size":self.replay_memory_size,
            "mini_batch_size":self.mini_batch_size,
            "epsilon_start":self.epsilon_start,
            "epsilon_min":self.epsilon_min,
            "epsilon_decay_start":self.decay_start,
            "epsilon_decay_end":self.decay_end,
            "episodes":episodes
        }


        with mlflow.start_run(
            run_name="DQN_training_1",
            log_system_metrics=True
        ):

            mlflow.log_params(params)
            
            for i in range(episodes):
                state,info=env.reset()
                terminated=False
                step_count=0
                truncated=False
                sync_count=0
                while (not terminated and not truncated):

                    if random.random()<epsilon:
                        action=env.action_space.sample()
                    else:
                        with torch.no_grad():
                            action=policy_dqn(self.state_to_dqn_input(state)).argmax().item()

                    
                    new_state,reward,terminated,truncated,info=env.step(action)

                    if terminated or truncated:
                        episode_info=info['episode']
                        mlflow.log_metrics({
                            "episode_reward":episode_info['r'],
                            "time_taken":episode_info['t'],
                            "episode_length":episode_info['l']
                        },step=i)

                    
                    memory.append((state,action,new_state,reward,terminated))

                    state=new_state
                    step_count+=1
                    sync_count+=1

                    if len(memory)>self.mini_batch_size and sync_count%4==0 :
                        mini_batch=memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch,policy_dqn,target_dqn)
                        
                    if sync_count>self.network_sync_steps:
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                        sync_count=0


                if i%5==0: 
                    print(f" epsiode : {i} completed")

                epsilon=self.get_epsilon(i)
                mlflow.log_metric(
                    "epsilon_history",
                    epsilon,
                    step=i
                )

            torch.save(policy_dqn.state_dict(),"./assets/lunar_dql.pt")
            mlflow.log_artifact(
                "./assets/lunar_dql.pt",
                artifact_path="models"
            )

        env.close()


        
    def optimize(self,batch,policy_dqn,target_dqn):


        current_q_list=[]
        target_q_list=[]

        states,actions,new_states,rewards,dones =zip(*batch)
        states = self.state_to_dqn_input(states).to(self.device)
        new_states = self.state_to_dqn_input(new_states).to(self.device)

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.bool,
            device=self.device
        )

        current_q_list = policy_dqn(states)

        with torch.no_grad():
            next_q_list = target_dqn(new_states)

            # Best Q value for each next state
            max_next_q = next_q_list.max(dim=1).values

            # If terminated:
            # target = reward
            #
            # Otherwise:
            # target = reward + discount * max_next_q

            target_values = rewards + (
                self.discount_factor * max_next_q * (~dones)
            )

        # -------------------------
        # Build target tensor
        # -------------------------

        target_q_list = current_q_list.detach().clone()

        target_q_list[
            torch.arange(len(actions), device=self.device),
            actions
        ] = target_values

        # -------------------------
        # Loss
        # -------------------------

        loss = self.loss_fn(
            current_q_list,
            target_q_list
        )

        mlflow.log_metric(
            "loss",
            loss.item()
        )
        self.loss_history.append(loss.item())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


    
    def test(self,epsidoes):
        env=gym.make('LunarLander-v3',
                continuous=False,
                render_mode="rgb_array"
            )

        env=gym.wrappers.RecordVideo(
            env,
            video_folder="./assets/videos/test",
            episode_trigger=lambda episode:True
        )

        num_state_size=env.observation_space.shape[0]
        num_action_size=env.action_space.n
        
        self.observation=env.observation_space
        policy_dqn=DQN(num_state_size,num_action_size)
        policy_dqn.load_state_dict(torch.load("./assets/lunar_dql.pt"))
        policy_dqn.eval()

        successful_landings=0

        for i in range(epsidoes):
            state,info=env.reset()
            terminated= False
            truncated=False
            total_reward=0
            while( not terminated and not truncated):
                with torch.no_grad():
                    action=policy_dqn(self.state_to_dqn_input(state)).argmax().item()

                state,reward,terminated,truncated,_ = env.step(action)
                total_reward+=reward

            if terminated and total_reward>=200:
                successful_landings+=1

            print(f"Episode {i} and total reward : {total_reward}")

        print(f"Successful landings : {successful_landings*100/epsidoes}")
        env.close()

        

    def state_to_dqn_input(self, states):
        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        low = torch.tensor(
            self.observation.low,
            dtype=torch.float32,
            device=self.device
        )

        high = torch.tensor(
            self.observation.high,
            dtype=torch.float32,
            device=self.device
        )

        normalized = 2 * (states - low) / (high - low) - 1

        return torch.clamp(normalized, -1, 1)



if __name__=="__main__":

    parser =argparse.ArgumentParser()
    parser.add_argument('--learning-rate',type=float,default=1e-3,help="learning rate of the model")
    parser.add_argument("--seed",type=int,default=232,help="seed for the experiment")
    parser.add_argument("--discount-factor",type=float,default=0.99,help="discount factor for the experiment")
    parser.add_argument("--network-sync-steps",type=int,default=32,help="steps for the target network to sync with policy")
    parser.add_argument("--replay-memory-size",type=int,default=100_000,help="size of replay memory")
    parser.add_argument("--batch_size",type=int,default=128,help="number of prev. exp. used to update the policy")

    parser.add_argument("--train-episodes",type=int,default=1_000,help="number of episodes to train the model")
    parser.add_argument("--is-eval",type=bool,default=False,help="flag to activate model test")
    parser.add_argument("--test-episodes",type=int,default=10,help="number of episodes for test")
    args=parser.parse_args()

    """
        python model_dqn.py --train-episodes 2500 
    """
    lunar_dql=LunarLanderDQL(
        args.learning_rate,
        args.discount_factor,
        args.network_sync_steps,
        args.replay_memory_size,
        args.batch_size,
        args.seed
    )

    if args.is_eval:
        lunar_dql.test(args.test_episodes)
    else:
        lunar_dql.train(args.train_episodes)


    