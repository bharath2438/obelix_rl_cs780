"""
python train_sac.py --obelix_py ./obelix.py --out sac_weights.pth --total_timesteps 2000000
"""

from __future__ import annotations
import argparse
import random
from collections import deque
import importlib.util

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ReplayBuffer:
    def __init__(self, cap: int, state_dim: int):
        self.cap = cap
        self.ptr = 0
        self.size = 0

        self.s = np.zeros((cap, state_dim), dtype=np.float32)
        self.a = np.zeros((cap, 1), dtype=np.int64)
        self.r = np.zeros((cap, 1), dtype=np.float32)
        self.s2 = np.zeros((cap, state_dim), dtype=np.float32)
        self.done = np.zeros((cap, 1), dtype=np.float32)

    def add(self, s, a, r, s2, done):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.s2[self.ptr] = s2
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.s[idx]),
            torch.LongTensor(self.a[idx]),
            torch.FloatTensor(self.r[idx]),
            torch.FloatTensor(self.s2[idx]),
            torch.FloatTensor(self.done[idx])
        )
    
    def __len__(self):
        return self.size

class ActorNetwork(nn.Module):
    def __init__(self, in_dim=72, n_actions=5):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, n_actions), std=0.01) # this has o/p dimension n_actions so that we have discrete output
        )

    def forward(self, x):
        logits = self.net(x)
        pi = F.softmax(logits, dim=-1)
        z = (pi == 0.0).float() * 1e-8
        log_pi = torch.log(pi + z)
        return pi, log_pi

    def sample_action(self, x):
        pi, _ = self.forward(x)
        dist = Categorical(pi)
        action = dist.sample()
        return action.item()

class TwinCriticNetwork(nn.Module):
    def __init__(self, in_dim=72, n_actions=5):
        super().__init__()
        # Q1
        self.q1_net = nn.Sequential(
            layer_init(nn.Linear(in_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, n_actions), std=1.0)
        )
        # Q2
        self.q2_net = nn.Sequential(
            layer_init(nn.Linear(in_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, n_actions), std=1.0)
        )

    def forward(self, x):
        return self.q1_net(x), self.q2_net(x)

def import_obelix(obelix_py: str):
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def get_stacked_state(frames: deque) -> np.ndarray:
    return np.concatenate(frames, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="sac_weights.pth")
    ap.add_argument("--total_timesteps", type=int, default=2000000)
    ap.add_argument("--max_steps", type=int, default=1000)
    
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--frame_stack", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)

    # hyperparameters for SAC
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--buffer_size", type=int, default=100_000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--alpha", type=float, default=0.1) # entropy temperature
    ap.add_argument("--warmup_steps", type=int, default=5000) # pure random steps to fill buffer
    ap.add_argument("--update_freq", type=int, default=1) # updates per environment step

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
    
    actor = ActorNetwork(in_dim=stacked_dim, n_actions=len(ACTIONS))
    critic = TwinCriticNetwork(in_dim=stacked_dim, n_actions=len(ACTIONS))
    critic_target = TwinCriticNetwork(in_dim=stacked_dim, n_actions=len(ACTIONS))
    critic_target.load_state_dict(critic.state_dict())

    actor_optimizer = optim.Adam(actor.parameters(), lr=args.lr)
    critic_optimizer = optim.Adam(critic.parameters(), lr=args.lr)
    
    replay = ReplayBuffer(cap=args.buffer_size, state_dim=stacked_dim)

    raw_s = env.reset(seed=args.seed)
    frames = deque([raw_s] * args.frame_stack, maxlen=args.frame_stack)
    s_stacked = get_stacked_state(frames)
    
    ep_ret = 0.0
    episodes = 0

    print("Starting Discrete SAC Training with Curiosity Wrapper...")

    for step in range(1, args.total_timesteps + 1):
        
        if step < args.warmup_steps:
            action_idx = np.random.randint(len(ACTIONS))
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(s_stacked).unsqueeze(0)
                action_idx = actor.sample_action(state_tensor)

        action_str = ACTIONS[action_idx]
        raw_s2, raw_r, raw_done = env.step(action_str, render=False)
        ep_ret += float(raw_r)

        # reward shaping and curiosity changes
        shaped_r = float(raw_r)
        shaped_done = bool(raw_done)

        if action_str != "FW":
            raw_s2[17] = 0

        if raw_s2[17] == 1:
            shaped_r += 200.0  
            shaped_r -= 5.0    
        
        if action_str != "FW":
            shaped_r -= 1.0  
        
        frames.append(raw_s2)
        s2_stacked = get_stacked_state(frames)
        
        scaled_r = shaped_r / 100.0
        
        replay.add(s_stacked, action_idx, scaled_r, s2_stacked, float(shaped_done))
        s_stacked = s2_stacked

        if shaped_done or (step % args.max_steps == 0):
            episodes += 1
            print(f"Global Step={step} | Ep={episodes} | Return={ep_ret:.1f}")
            ep_ret = 0.0
            raw_s = env.reset()
            frames = deque([raw_s] * args.frame_stack, maxlen=args.frame_stack)
            s_stacked = get_stacked_state(frames)

        if step >= args.warmup_steps and step % args.update_freq == 0:
            b_s, b_a, b_r, b_s2, b_done = replay.sample(args.batch_size)

            with torch.no_grad():
                pi_next, log_pi_next = actor(b_s2)
                q1_tgt, q2_tgt = critic_target(b_s2)
                min_q_tgt = torch.min(q1_tgt, q2_tgt)
                
                v_next = (pi_next * (min_q_tgt - args.alpha * log_pi_next)).sum(dim=1, keepdim=True)
                q_target = b_r + args.gamma * (1 - b_done) * v_next

            q1, q2 = critic(b_s)
            q1_a = q1.gather(1, b_a)
            q2_a = q2.gather(1, b_a)

            critic_loss = F.mse_loss(q1_a, q_target) + F.mse_loss(q2_a, q_target)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            pi, log_pi = actor(b_s)
            with torch.no_grad():
                q1_pi, q2_pi = critic(b_s)
                min_q_pi = torch.min(q1_pi, q2_pi)

            actor_loss = (pi * (args.alpha * log_pi - min_q_pi)).sum(dim=1).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            for param, target_param in zip(critic.parameters(), critic_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

        if step % 50000 == 0:
            torch.save(actor.state_dict(), args.out)

    torch.save(actor.state_dict(), args.out)
    print("Training Complete. Saved to:", args.out)

if __name__ == "__main__":
    main()