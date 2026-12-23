import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

output_dir = "heatmaps_output"
os.makedirs(output_dir, exist_ok=True)

datasets = [
    {"name": "Heart Disease", "id": 45},
    {"name": "Breast Cancer", "id": 17},
    {"name": "Maternal Health Risk", "id": 863},
    {"name": "Chronic Kidney Disease", "id": 336}
]

for ds in datasets:
    try:
        print(f"Fetching {ds['name']} (ID: {ds['id']})...")
        data = fetch_ucirepo(id=ds['id'])
        df = data.data.features
        
        # Select numeric
        df_numeric = df.select_dtypes(include=['number'])
        if df_numeric.empty:
            print(f"Skipping {ds['name']}: no numeric columns.")
            continue
            
        corr = df_numeric.corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1, 
                    square=True, linewidths=.5, cbar_kws={"shrink": .8})
        plt.title(f'Correlation Heatmap - {ds["name"]}', fontsize=16)
        plt.tight_layout()
        
        out_file = os.path.join(output_dir, f'{ds["name"].replace(" ", "_").lower()}_heatmap.png')
        plt.savefig(out_file, dpi=150)
        plt.close()
        print(f"Saved heatmap to {out_file}")
    except Exception as e:
        print(f"Failed to process {ds['name']}: {e}")

print("Done!")
