import os
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Identify CSV files in the causal_argumentation-main directory or root
csv_files = glob.glob('**/*.csv', recursive=True)
csv_files = [f for f in csv_files if not ('test' in f.lower() or 'scores' in f.lower() or 'rank' in f.lower() or 'comparison' in f.lower())]

datasets = {
    'heart_disease': None,
    'breast_cancer': None,
    'diabetes': None,
    'maternal_health': None
}

for f in csv_files:
    fname = os.path.basename(f).lower()
    if 'heart' in fname: datasets['heart_disease'] = f
    elif 'breast' in fname or 'cancer' in fname: datasets['breast_cancer'] = f
    elif 'diabet' in fname: datasets['diabetes'] = f
    elif 'maternal' in fname: datasets['maternal_health'] = f

output_dir = "heatmaps_output"
os.makedirs(output_dir, exist_ok=True)

for name, path in datasets.items():
    if path and os.path.exists(path):
        print(f"Processing {name} from {path}...")
        try:
            df = pd.read_csv(path)
            
            # Select only numeric columns for correlation
            df_numeric = df.select_dtypes(include=['number'])
            
            if df_numeric.empty:
                print(f"Skipping {name}: No numeric columns found.")
                continue
                
            corr = df_numeric.corr()
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1, 
                        square=True, linewidths=.5, cbar_kws={"shrink": .8})
            plt.title(f'Correlation Heatmap - {name.replace("_", " ").title()}', fontsize=16)
            plt.tight_layout()
            
            out_file = os.path.join(output_dir, f'{name}_heatmap.png')
            plt.savefig(out_file, dpi=150)
            plt.close()
            print(f"Saved heatmap to {out_file}")
        except Exception as e:
            print(f"Error processing {name}: {e}")

print("Done generating heatmaps!")
