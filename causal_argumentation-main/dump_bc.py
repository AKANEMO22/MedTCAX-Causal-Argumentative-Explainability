import json
nb = json.load(open('causal_arg_with_tier.ipynb', encoding='utf-8'))
res = []
capture = False
for i, c in enumerate(nb['cells']):
    text = ''.join(c['source']).lower()
    if c['cell_type'] == 'markdown' and 'breast cancer' in text:
        capture = True
    if capture:
        res.append('\n--- Cell ' + str(i) + ' (' + c['cell_type'] + ') ---\n' + ''.join(c['source']))
    if capture and c['cell_type'] == 'markdown' and len(res) > 5 and 'heart disease' in text:
        break
open('breast_cancer_cells.txt', 'w', encoding='utf-8').write('\n'.join(res))
