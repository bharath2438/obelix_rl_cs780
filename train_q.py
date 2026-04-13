"""
python train_q.py --obelix_py ./obelix.py --out q_table.pkl --total_episodes 10000
"""

import argparse
import random
import pickle
import numpy as np
from collections import defaultdict
import importlib.util

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]

def import_obelix(obelix_py: str):
    spec = importlib.util.spec_from_file_location("obelix_env", obelix_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def get_state_key(obs: np.ndarray):
    return tuple(obs.astype(int))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="q_table.pkl")
    ap.add_argument("--total_episodes", type=int, default=10000)
    ap.add_argument("--max_steps", type=int, default=1000)
    
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)

    # Q-Learning Hyperparameters
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--epsilon_start", type=float, default=1.0)
    ap.add_argument("--epsilon_min", type=float, default=0.1)
    ap.add_argument("--epsilon_decay", type=float, default=0.9995)

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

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

    q_table = defaultdict(lambda: np.zeros(len(ACTIONS)))
    
    epsilon = args.epsilon_start

    print("Starting Tabular Q-Learning...")

    for episode in range(1, args.total_episodes + 1):
        raw_obs = env.reset()
        state = get_state_key(raw_obs)
        ep_ret = 0.0

        for step in range(args.max_steps):
            # epsilon-greedy
            if random.random() < epsilon:
                action_idx = random.randint(0, len(ACTIONS) - 1)
            else:
                action_idx = int(np.argmax(q_table[state]))

            action_str = ACTIONS[action_idx]
            
            next_raw_obs, reward, done = env.step(action_str, render=False)
            next_state = get_state_key(next_raw_obs)
            
            ep_ret += reward

            best_next_q = np.max(q_table[next_state])
            td_target = reward + args.gamma * best_next_q * (not done)
            td_error = td_target - q_table[state][action_idx]
            
            q_table[state][action_idx] += args.alpha * td_error

            state = next_state

            if done:
                break

        # epsilon inline decay
        epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)

        if episode % 100 == 0:
            print(f"Episode: {episode} | Return: {ep_ret:.1f} | Epsilon: {epsilon:.3f} | Unique States Explored: {len(q_table)}")

    # standard dict better for saving
    final_q_table = dict(q_table)
    with open(args.out, "wb") as f:
        pickle.dump(final_q_table, f)
        
    print(f"Training Complete. Saved {len(final_q_table)} states to {args.out}")

if __name__ == "__main__":
    main()