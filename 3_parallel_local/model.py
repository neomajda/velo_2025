from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
import pandas as pd


@dataclass
class State:
    mailly: int
    moulin: int
    unmet_mailly: int = 0
    unmet_moulin: int = 0


def step(
    state: State,
    p1: float,
    p2: float,
    rng: np.random.Generator,
    metrics: Dict[str, int],
) -> State:
    
    if rng.random() < p1:
        if state.mailly > 0:
            state.mailly -= 1
            state.moulin += 1
        else:
            state.unmet_mailly += 1

    if rng.random() < p2:
        if state.moulin > 0:
            state.moulin -= 1
            state.mailly += 1
        else:
            state.unmet_moulin += 1

    return state


def run_simulation(
    initial_mailly: int,
    initial_moulin: int,
    steps: int,
    p1: float,
    p2: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    
    rng = np.random.default_rng(seed)
    current_state = State(mailly=initial_mailly, moulin=initial_moulin)
    metrics_tracker = {} 
    history = []

    for t in range(steps):
        history.append({
            'time': t,
            'mailly': current_state.mailly,
            'moulin': current_state.moulin
        })
        
        step(current_state, p1, p2, rng, metrics_tracker)

    df = pd.DataFrame(history)

    final_metrics = {
        'mailly': current_state.mailly,
        'moulin': current_state.moulin,
        'unmet_mailly': current_state.unmet_mailly,
        'unmet_moulin': current_state.unmet_moulin,
        'final_imbalance': current_state.mailly - current_state.moulin
    }

    return df, final_metrics