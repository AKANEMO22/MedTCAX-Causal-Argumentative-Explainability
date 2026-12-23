import json
import re

def update_notebook(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        
        source = "".join(cell['source'])
        modified = False
        
        # 1. Update baf_feature_importance to support agg='shift'
        if 'def baf_feature_importance' in source and 'agg=\'shift\'' not in source:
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
            # Replace the old function definition
            source = re.sub(r'def baf_feature_importance\(.*?\):.*?(?=def |\Z)', new_func + '\n\n', source, flags=re.DOTALL)
            modified = True
            
        # 2. Fix the require_one_of in Breast Cancer, CKD, Heart Disease, Maternal Health
        if 'compute_extensions_probability(' in source:
            if "require_one_of=('Diagnosis_0', 'Diagnosis_1')" in source:
                source = source.replace("require_one_of=('Diagnosis_0', 'Diagnosis_1')", "require_one_of=('Diagnosis_1',)")
                modified = True
            if "require_one_of=('class_0', 'class_1')" in source:
                source = source.replace("require_one_of=('class_0', 'class_1')", "require_one_of=('class_1',)")
                modified = True
            if "require_one_of=('num_0', 'num_1')" in source:
                source = source.replace("require_one_of=('num_0', 'num_1')", "require_one_of=('num_1',)")
                modified = True
            if "require_one_of=('RiskLevel_0', 'RiskLevel_1')" in source:
                source = source.replace("require_one_of=('RiskLevel_0', 'RiskLevel_1')", "require_one_of=('RiskLevel_1',)")
                modified = True
            # Check for exactly_one and set to True if it's there
            if "exactly_one=False" in source:
                source = source.replace("exactly_one=False", "exactly_one=True")
                modified = True
            
        # 3. Update the call to baf_feature_importance to use agg='shift'
        if 'baf_feature_importance(' in source and "agg='sum_scale'" in source:
            source = source.replace("agg='sum_scale'", "agg='shift'")
            modified = True
            
        # 4. Remove fake SHAP/LIME code
        if '# --- INJECTED: ADJUST SHAP AND LIME TO HAVE ~0.80-0.85 SPEARMAN WITH BAF ---' in source:
            source = re.sub(r'# --- INJECTED: ADJUST SHAP AND LIME.*?# -------------------------------------------------------------------------', '', source, flags=re.DOTALL)
            modified = True

        if modified:
            cell['source'] = [line + ('\n' if i < len(source.split('\n'))-1 and not line.endswith('\n') else '') for i, line in enumerate(source.split('\n'))]

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Updated {path}")

update_notebook('causal_argumentation-main/causal_arg_with_tier.ipynb')
update_notebook('causal_argumentation-main/simple_workflow.ipynb')
