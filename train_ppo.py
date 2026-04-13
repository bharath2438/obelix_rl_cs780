"""
python train_ppo.py --obelix_py ./obelix.py --out ppo_weights.pth --total_timesteps 2000000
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
from torch.distributions.categorical import Categorical

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """Orthogonal initialization"""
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

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

def import_obelix(obelix_py: str):
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def get_stacked_state(frames: deque):
    return np.concatenate(frames, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="ppo_weights.pth")
    ap.add_argument("--total_timesteps", type=int, default=2000000)
    ap.add_argument("--max_steps", type=int, default=1000)
    
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--frame_stack", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)

    # These are specific to PPO only
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num_steps", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--update_epochs", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip_coef", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.05)
    ap.add_argument("--vf_coef", type=float, default=0.5)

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

    # Use frame stacking anyway because produces better results.
    stacked_dim = OBS_DIM * args.frame_stack
    agent = ActorCritic(in_dim=stacked_dim, n_actions=len(ACTIONS))
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    # Buffer Storage
    obs = torch.zeros((args.num_steps, stacked_dim), dtype=torch.float32)
    actions = torch.zeros((args.num_steps,), dtype=torch.float32)
    logprobs = torch.zeros((args.num_steps,), dtype=torch.float32)
    rewards = torch.zeros((args.num_steps,), dtype=torch.float32)
    dones = torch.zeros((args.num_steps,), dtype=torch.float32)
    values = torch.zeros((args.num_steps,), dtype=torch.float32)

    global_step = 0
    num_updates = args.total_timesteps // args.num_steps

    # environment
    raw_s = env.reset(seed=args.seed)
    frames = deque([raw_s] * args.frame_stack, maxlen=args.frame_stack)
    next_obs = torch.tensor(get_stacked_state(frames), dtype=torch.float32)
    next_done = torch.zeros(1)
    
    ep_ret = 0.0

    print("Starting PPO Training with Curiosity changes...")

    for update in range(1, num_updates + 1):
        agent.eval()
        for step in range(0, args.num_steps):
            global_step += 1
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs.unsqueeze(0))
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # environment step
            action_str = ACTIONS[action.item()]
            raw_s2, raw_r, raw_done = env.step(action_str, render=False)
            
            ep_ret += float(raw_r)

            # reward shaping for curiosity
            shaped_r = float(raw_r)
            shaped_done = bool(raw_done)

            # If the robot chose to turn, it cannot physically be dashing the wall.
            # Force the stuck flag to 0 so the network isn't unfairly trapped.
            if action_str != "FW":
                raw_s2[17] = 0

            # Change Obelix's massive -200 wall penalty and replace it with a mild -5.
            # do NOT set shaped_done = True. The robot must survive to learn to turn away!
            if raw_s2[17] == 1:
                shaped_r += 200.0
                shaped_r -= 5.0
            
            # Dizziness Penalty
            if action_str != "FW":
                shaped_r -= 1.0  

            frames.append(raw_s2)
            next_obs = torch.tensor(get_stacked_state(frames), dtype=torch.float32)
            
            # reward scaling to avoid extreme priority given to certain decisions
            scaled_r = shaped_r / 100.0
            rewards[step] = torch.tensor(scaled_r).view(-1)
            
            next_done = torch.tensor([float(shaped_done)])
            done = shaped_done 

            if done:
                print(f"Global Step={global_step} | Ep Return={ep_ret:.1f}")
                ep_ret = 0.0
                raw_s = env.reset()
                frames = deque([raw_s] * args.frame_stack, maxlen=args.frame_stack)
                next_obs = torch.tensor(get_stacked_state(frames), dtype=torch.float32)

        # (GAE) from lecture notes
        with torch.no_grad():
            next_value = agent.get_value(next_obs.unsqueeze(0)).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done.item()
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # PPO 
        agent.train()
        b_obs = obs.reshape((-1, stacked_dim))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Normalization
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        b_inds = np.arange(args.num_steps)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.num_steps, args.batch_size):
                end = start + args.batch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                # Clipping
                mb_advantages = b_advantages[mb_inds]
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value Loss
                v_loss = nn.functional.mse_loss(newvalue.flatten(), b_returns[mb_inds])

                # Entropy Loss
                entropy_loss = entropy.mean()

                # Total Loss
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # Save weights every 10th update
        if update % 10 == 0:
            torch.save(agent.state_dict(), args.out)

    torch.save(agent.state_dict(), args.out)
    print("Training Complete. Saved to:", args.out)

if __name__ == "__main__":
    main()