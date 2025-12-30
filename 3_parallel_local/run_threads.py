import argparse
from pathlib import Path
import threading
import pandas as pd
import matplotlib.pyplot as plt

from model import State, run_simulation

def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_params = script_dir / "params.csv"
    default_out = script_dir / "results_threads"

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default=str(default_params))
    parser.add_argument("--out_dir", type=str, default=str(default_out))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()

def worker(row, results, lock, semaphore):
    with semaphore:
        try:
            state = run_simulation(
                steps=int(row["steps"]),
                p1=float(row["p1"]),
                p2=float(row["p2"]),
                initial_mailly=int(row["init_mailly"]),
                initial_moulin=int(row["init_moulin"]),
                seed=int(row["seed"])
            )
            
            data = row.to_dict()
            if hasattr(state, "__dict__"):
                data.update(state.__dict__)
            
            with lock:
                results.append(data)
        except Exception as e:
            print(f"Error in worker: {e}")

def main():
    args = parse_args()
    
    params_path = Path(args.params)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if not params_path.exists():
        print(f"Erreur: Le fichier {params_path} est introuvable.")
        return

    df = pd.read_csv(params_path)
    
    results = []
    lock = threading.Lock()
    semaphore = threading.Semaphore(args.workers)
    threads = []
    
    for _, row in df.iterrows():
        t = threading.Thread(target=worker, args=(row, results, lock, semaphore))
        t.start()
        threads.append(t)
        
    for t in threads:
        t.join()
        
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(out_dir / "metrics.csv", index=False)
        print(f"Terminé (Threads). Résultats dans {out_dir}")
        
        if args.plot:
            results_df.hist(figsize=(10, 8))
            plt.tight_layout()
            plt.savefig(out_dir / "metrics.png")

if __name__ == "__main__":
    main()