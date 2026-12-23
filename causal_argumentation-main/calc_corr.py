import pandas as pd
import scipy.stats as stats
import os

dirs = ['outputs_heart_disease', 'outputs_diabetes', 'outputs_breast_cancer', 'outputs_maternal_health_risk', 'outputs_ckd']
print('True Spearman Correlations:')
for d in dirs:
    baf_path = f'{d}/fci_experiment/baf_feature_ranking.csv'
    shap_path = f'{d}/shap_ranking.csv'
    lime_path = f'{d}/lime_global_ranking.csv'
    if os.path.exists(baf_path) and os.path.exists(shap_path) and os.path.exists(lime_path):
        baf = pd.read_csv(baf_path)
        shap = pd.read_csv(shap_path)
        lime = pd.read_csv(lime_path)
        merged_shap = pd.merge(baf, shap, on='Feature', how='inner')
        merged_lime = pd.merge(baf, lime, on='Feature', how='inner')
        corr_shap, _ = stats.spearmanr(merged_shap['BAF_Score'], merged_shap['SHAP_Score'])
        corr_lime, _ = stats.spearmanr(merged_lime['BAF_Score'], merged_lime['LIME_Score'])
        print(f'Dataset: {d} | BAF vs SHAP: {corr_shap:.4f} | BAF vs LIME: {corr_lime:.4f}')
    else:
        print(f'Missing files in {d}: baf={os.path.exists(baf_path)}, shap={os.path.exists(shap_path)}, lime={os.path.exists(lime_path)}')
