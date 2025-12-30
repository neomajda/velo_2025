import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from model import State, run_simulation

def parse_args():

    script_dir = Path(__file__).resolve().parent
    default_params = script_dir / "params.csv"
    default_out = script_dir / "resuluts_run_serial"

    parser = argparse.ArgumentParser(description="Simulation Velo 2025 - Serial Sweep")
    parser.add_argument("--params", type=str, required=True, default=str(default_params))
    parser.add_argument("--out_dir", type=str, default="./velo_2025/2_serial_param_sweep/output_serial")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--smooth_window", type=int, default=1)
    return parser.parse_args()

def main():
    args = parse_args()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Lecture des paramètres depuis : {args.params}")
    
    try:
        params_df = pd.read_csv(args.params)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {args.params} n'existe pas.")
        return

    all_metrics = []

    print(f"Lancement de {len(params_df)} simulations...")
    
    for i, row in params_df.iterrows():
        run_id = i + 1
        
        init_mailly = int(row['init_mailly'])
        init_moulin = int(row['init_moulin'])
        steps = int(row['steps'])
        p1 = float(row['p1'])
        p2 = float(row['p2'])
        seed = int(row['seed'])

        df, metrics = run_simulation(
            initial_mailly=init_mailly,
            initial_moulin=init_moulin,
            steps=steps,
            p1=p1,
            p2=p2,
            seed=seed
        )

        metrics['run_id'] = run_id
        metrics.update(row.to_dict()) 
        all_metrics.append(metrics)

        if args.plot:
            plt.figure(figsize=(10, 6))
            
            if args.smooth_window > 1:
                data_mailly = df['mailly'].rolling(window=args.smooth_window).mean()
                data_moulin = df['moulin'].rolling(window=args.smooth_window).mean()
                title_suffix = f"(Lissé {args.smooth_window})"
            else:
                data_mailly = df['mailly']
                data_moulin = df['moulin']
                title_suffix = ""

            plt.plot(df['time'], data_mailly, label='Mailly')
            plt.plot(df['time'], data_moulin, label='Moulin')
            
            plt.xlabel('Temps')
            plt.ylabel('Nombre de vélos')
            plt.title(f'Simulation Run #{run_id} {title_suffix}')
            plt.legend()
            plt.grid(True)
            
            plot_filename = out_dir / f"run_{run_id}.png"
            plt.savefig(plot_filename)
            plt.close()

    results_df = pd.DataFrame(all_metrics)
    metrics_file = out_dir / "metrics.csv"
    results_df.to_csv(metrics_file, index=False)
    
    print(f"Terminé ! Résultats globaux sauvegardés dans : {metrics_file}")

if __name__ == "__main__":
    main()