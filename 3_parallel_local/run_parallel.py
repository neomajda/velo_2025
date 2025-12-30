import argparse
from pathlib import Path
import multiprocessing as mp
import pandas as pd
import matplotlib.pyplot as plt
from model import State, run_simulation

def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_params = script_dir / "params.csv"
    default_out = script_dir / "results_run_parallel"

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default=str(default_params))
    parser.add_argument("--out_dir", type=str, default=str(default_out))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()

def worker_task(row_dict):
    try:
        state = run_simulation(
            steps=int(row_dict["steps"]),
            p1=float(row_dict["p1"]),
            p2=float(row_dict["p2"]),
            initial_mailly=int(row_dict["init_mailly"]),
            initial_moulin=int(row_dict["init_moulin"]),
            seed=int(row_dict["seed"])
        )
        
        result = row_dict.copy()
        if hasattr(state, "__dict__"):
            result.update(state.__dict__)
        return result
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    args = parse_args()
    
    params_path = Path(args.params)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(params_path)
    tasks = [row.to_dict() for _, row in df.iterrows()]
    
    with mp.Pool(processes=args.workers) as pool:
        results = pool.map(worker_task, tasks)
    
    results = [r for r in results if r is not None]
    
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(out_dir / "metrics.csv", index=False)
        
        if args.plot:
            results_df.hist(figsize=(10, 8))
            plt.tight_layout()
            plt.savefig(out_dir / "metrics_parallel.png")

if __name__ == "__main__":
    main()