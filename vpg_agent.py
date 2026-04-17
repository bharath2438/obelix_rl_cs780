from __future__ import annotations
from typing import List, Optional
import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
FRAME_STACK = 4
STACKED_DIM = OBS_DIM * FRAME_STACK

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

    def get_action_logits(self, x):
        return self.actor(x)

_model: Optional[ActorCritic] = None
_frames: Optional[deque] = None
_escape_sequence: List[str] = []

def reset_agent():
    """Clears short-term memory and reflexes at the start of a new episode."""
    global _frames, _escape_sequence
    _frames = None
    _escape_sequence = []

def _load_once():
    global _model
    if _model is not None:
        return
    
    here = os.path.dirname(__file__)
    wpath = os.path.join(here, "vpg_weights.pth")
    
    if not os.path.exists(wpath):
        raise FileNotFoundError(
            "vpg_weights.pth not found next to agent.py. Ensure you ran train_vpg.py first."
        )
    
    m = ActorCritic(in_dim=STACKED_DIM, n_actions=len(ACTIONS))
    sd = torch.load(wpath, map_location="cpu")
    
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
        
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _frames, _escape_sequence
    _load_once()

    # --- THE HEURISTIC SHIELD ---
    if obs[17] == 1 and not _escape_sequence:
        _escape_sequence = ["L45", "L45", "L45", "L45", "FW", "FW"]
    
    if _escape_sequence:
        if _frames is None:
            _frames = deque([obs] * FRAME_STACK, maxlen=FRAME_STACK)
        else:
            _frames.append(obs)
        return _escape_sequence.pop(0)
    # ----------------------------

    # Manage standard POMDP Frame Stacking
    if _frames is None:
        _frames = deque([obs] * FRAME_STACK, maxlen=FRAME_STACK)
    else:
        _frames.append(obs)

    stacked_obs = np.concatenate(_frames, axis=0)
    x = torch.tensor(stacked_obs, dtype=torch.float32).unsqueeze(0)
    
    # Deterministic evaluation via argmax
    logits = _model.get_action_logits(x).squeeze(0).cpu().numpy()
    best_action_idx = int(np.argmax(logits))

    return ACTIONS[best_action_idx]