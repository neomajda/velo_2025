import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from mpi4py import MPI

from model import State, run_simulation

def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_params = script_dir / "params.csv"
    default_out = script_dir / "results_run_mpi"

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default=str(default_params)) 
    parser.add_argument("--out_dir", type=str, default=str(default_out))
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()

def run_task(row_dict):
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
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    args = None
    tasks_to_scatter = None
    
    if rank == 0:
        args = parse_args()
        params_path = Path(args.params)
        df = pd.read_csv(params_path)
        all_tasks = [row.to_dict() for _, row in df.iterrows()]
        
        tasks_to_scatter = [[] for _ in range(size)]
        for i, task in enumerate(all_tasks):
            tasks_to_scatter[i % size].append(task)
            
    args = comm.bcast(args, root=0)
    local_tasks = comm.scatter(tasks_to_scatter, root=0)
    
    local_results = []
    for task in local_tasks:
        res = run_task(task)
        if res:
            local_results.append(res)
            
    all_results = comm.gather(local_results, root=0)
    
    if rank == 0:
        flat_results = [item for sublist in all_results for item in sublist]
        
        if flat_results:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            
            results_df = pd.DataFrame(flat_results)
            results_df.to_csv(out_dir / "metrics.csv", index=False)
            
            if args.plot:
                results_df.hist(figsize=(10, 8))
                plt.tight_layout()
                plt.savefig(out_dir / "metrics_mpi.png")

if __name__ == "__main__":
    main()