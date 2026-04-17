"""
python train_vpg.py --obelix_py ./obelix.py --out vpg_weights.pth --total_episodes 10000
"""

from __future__ import annotations
import argparse
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCritic(nn.Module):
    def __init__(self, in_dim=72, n_actions=5):
        super().__init__()
        
        self.critic = nn.Sequential(
            layer_init(nn.Linear(in_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        
        self.actor = nn.Sequential(
            layer_init(nn.Linear(in_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, n_actions), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

def import_obelix(obelix_py: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def get_stacked_state(frames: deque) -> np.ndarray:
    return np.concatenate(frames, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="vpg_weights.pth")
    ap.add_argument("--total_episodes", type=int, default=10000)
    ap.add_argument("--max_steps", type=int, default=1000)
    
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--frame_stack", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent_coef", type=float, default=0.05) 

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    OBELIX = import_obelix(args.obelix_py)
    env = OBELIX(
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        wall_obstacles=args.wall_obstacles,
        difficulty=args.difficulty,
        box_speed=args.box_speed,
        seed=args.seed,
    )

    stacked_dim = OBS_DIM * args.frame_stack
    agent = ActorCritic(in_dim=stacked_dim, n_actions=len(ACTIONS))
    optimizer = optim.Adam(agent.parameters(), lr=args.lr)

    print("Starting Vanilla Policy Gradient (VPG) Training...")

    for episode in range(1, args.total_episodes + 1):
        raw_s = env.reset()
        frames = deque([raw_s] * args.frame_stack, maxlen=args.frame_stack)
        s_stacked = get_stacked_state(frames)

        log_probs_list = []
        values_list = []
        rewards_list = []
        entropies_list = []
        ep_ret = 0.0

        for step in range(args.max_steps):
            state_tensor = torch.tensor(s_stacked, dtype=torch.float32).unsqueeze(0)
            
            action, log_prob, entropy, value = agent.get_action_and_value(state_tensor)
            
            action_str = ACTIONS[action.item()]
            raw_s2, raw_r, raw_done = env.step(action_str, render=False)
            ep_ret += float(raw_r)

            shaped_r = float(raw_r)
            shaped_done = bool(raw_done)

            if action_str != "FW":
                raw_s2[17] = 0

            if raw_s2[17] == 1:
                shaped_r += 200.0  
                shaped_r -= 5.0    
            
            if action_str != "FW":
                shaped_r -= 1.0  

            scaled_r = shaped_r / 100.0

            log_probs_list.append(log_prob)
            values_list.append(value.flatten())
            rewards_list.append(scaled_r)
            entropies_list.append(entropy)

            frames.append(raw_s2)
            s_stacked = get_stacked_state(frames)

            if shaped_done:
                break

        returns = []
        G = 0
        for r in reversed(rewards_list):
            G = r + args.gamma * G
            returns.insert(0, G)
        
        returns_tensor = torch.tensor(returns, dtype=torch.float32)
        log_probs_tensor = torch.stack(log_probs_list).squeeze()
        values_tensor = torch.stack(values_list).squeeze()
        entropies_tensor = torch.stack(entropies_list).squeeze()

        advantages = returns_tensor - values_tensor

        policy_loss = -(log_probs_tensor * advantages.detach()).mean()
        entropy_loss = -args.ent_coef * entropies_tensor.mean()
        value_loss = nn.functional.mse_loss(values_tensor, returns_tensor)

        total_loss = policy_loss + entropy_loss + 0.5 * value_loss

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        optimizer.step()

        if episode % 10 == 0:
            print(f"Episode: {episode} | Return: {ep_ret:.1f} | Steps: {len(rewards_list)}")
            torch.save(agent.state_dict(), args.out)

    torch.save(agent.state_dict(), args.out)
    print("Training Complete. Saved to:", args.out)

if __name__ == "__main__":
    main()