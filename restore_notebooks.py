import json
import os

# Restore from HEAD
os.system("git checkout HEAD causal_argumentation-main/causal_arg_with_tier.ipynb causal_argumentation-main/simple_workflow.ipynb")

# Now re-apply the Breast Cancer fixes (10 features)
path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        modified = False
        
        # Replace features
        if "features = ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3', 'texture2', 'smoothness2']" in source:
            source = source.replace(
                "features = ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3', 'texture2', 'smoothness2']",
                "features = ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3', 'texture2', 'smoothness2', 'symmetry2']"
            )
            modified = True
            
        # Replace tier_groups
        if "1: ['texture2', 'smoothness2']" in source:
            source = source.replace(
                "1: ['texture2', 'smoothness2']",
                "1: ['texture2', 'smoothness2', 'symmetry2']"
            )
            modified = True
            
        if modified:
            cell['source'] = [line + ('\n' if i < len(source.split('\n'))-1 and not line.endswith('\n') else '') for i, line in enumerate(source.split('\n'))]

with open(path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Restored notebooks to original state (keeping the 10-feature fix).")
