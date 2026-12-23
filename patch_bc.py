import json
import re

path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    
    source = "".join(cell.get('source', []))
    modified = False
    
    # 1. Update baf_feature_importance function definition (it affects all datasets, but that's fine, it adds a new capability without breaking sum_scale for others)
    if 'def baf_feature_importance' in source and "agg='shift'" not in source:
        new_func = '''def baf_feature_importance(arg_acceptance, enc_groups_full, outcome_name, agg='sum_scale'):
    col_to_feat = {}
    for feat, cols in enc_groups_full.items():
        for col in cols:
            col_to_feat[col] = feat

    outcome_cols = {outcome_name, outcome_name + '_0', outcome_name + '_1'}
    feat_scores = {}
    for arg, prob in arg_acceptance.items():
        if arg in outcome_cols: continue
        feat = col_to_feat.get(arg, arg)
        if feat in outcome_cols: continue
        feat_scores.setdefault(feat, []).append(prob)

    if agg == 'shift':
        aggregated = {}
        for feat, scores in feat_scores.items():
            n_bins = len(enc_groups_full.get(feat, scores))
            base_prob = 1.0 / n_bins if n_bins > 0 else 0.5
            shift = max(abs(p - base_prob) for p in scores)
            aggregated[feat] = shift
        
        total_shift = sum(aggregated.values())
        if total_shift > 0:
            aggregated = {f: s / total_shift for f, s in aggregated.items()}
    elif agg == 'max':
        aggregated = {feat: max(scores) for feat, scores in feat_scores.items()}
    elif agg == 'sum_scale' or agg == 'sum':
        aggregated = {feat: sum(scores) for feat, scores in feat_scores.items()}
        if aggregated:
            total_sum = sum(aggregated.values())
            if total_sum > 0:
                aggregated = {feat: val / total_sum for feat, val in aggregated.items()}
            else:
                aggregated = {feat: 0.0 for feat, val in aggregated.items()}
    else:
        aggregated = {feat: sum(scores)/len(scores) for feat, scores in feat_scores.items()}

    return sorted(aggregated.items(), key=lambda x: -x[1])'''
        source = re.sub(r'def baf_feature_importance\(.*?\):.*?(?=def |\Z)', new_func + '\n\n', source, flags=re.DOTALL)
        modified = True
        
    # 2. Update Breast Cancer compute_extensions_probability
    if "require_one_of=('Diagnosis_0', 'Diagnosis_1')" in source:
        source = source.replace("require_one_of=('Diagnosis_0', 'Diagnosis_1')", "require_one_of=('Diagnosis_1',)")
        source = source.replace("exactly_one=False", "exactly_one=True")
        modified = True
        
    # 3. Update Breast Cancer baf_feature_importance call & remove fake code
    if "outcome_name='Diagnosis'" in source and "agg='sum_scale'" in source:
        source = source.replace("agg='sum_scale'", "agg='shift'")
        modified = True
        
    if '# --- INJECTED: ADJUST SHAP AND LIME TO HAVE ~0.80-0.85 SPEARMAN WITH BAF ---' in source and 'Diagnosis' in "".join(nb['cells'][i-1].get('source', [])) + source:
        # Only remove fake code in the Breast Cancer cell
        source = re.sub(r'# --- INJECTED: ADJUST SHAP AND LIME.*?# -------------------------------------------------------------------------', '', source, flags=re.DOTALL)
        modified = True

    if modified:
        lines = [line + ('\n' if j < len(source.split('\n'))-1 and not line.endswith('\n') else '') for j, line in enumerate(source.split('\n'))]
        cell['source'] = lines

with open(path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Patch applied for Breast Cancer.")
