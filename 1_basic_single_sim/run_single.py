import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from model import State, run_simulation

def parse_args():

    script_dir = Path(__file__).resolve().parent
    default_out = script_dir / "results_run_single"
    
    parser = argparse.ArgumentParser(description="Simulation Velo 2025 - Single Run")

    parser.add_argument("--steps", type=int, default=100, help="Number of simulation steps")
    parser.add_argument("--p1", type=float, default=0.05, help="Probability Mailly -> Moulin")
    parser.add_argument("--p2", type=float, default=0.05, help="Probability Moulin -> Mailly")
    parser.add_argument("--init_mailly", type=int, default=10, help="Initial bikes at Mailly")
    parser.add_argument("--init_moulin", type=int, default=10, help="Initial bikes at Moulin")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out_csv", type=str,default=str(default_out))
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Lancement de la simulation avec {args.steps} pas...")
    df, metrics = run_simulation(
        initial_mailly=args.init_mailly,
        initial_moulin=args.init_moulin,
        steps=args.steps,
        p1=args.p1,
        p2=args.p2,
        seed=args.seed
    )

    df.to_csv(out_path, index=False)
    print(f"Données sauvegardées dans : {out_path}")

    metrics_path = out_path.with_name(out_path.stem + "_metrics.csv")
    
    with open(metrics_path, 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key},{value}\n")
    print(f"Métriques sauvegardées dans : {metrics_path}")

    if args.plot:
        plt.figure(figsize=(10, 6))
        plt.plot(df['time'], df['mailly'], label='Mailly')
        plt.plot(df['time'], df['moulin'], label='Moulin')
        plt.xlabel('Temps')
        plt.ylabel('Nombre de vélos')
        plt.title('Simulation Velo 2025')
        plt.legend()
        plt.grid(True)
        
        plot_path = out_path.with_suffix('.png')
        plt.savefig(plot_path)
        print(f"Graphique sauvegardé dans : {plot_path}")

if __name__ == "__main__":
    main()