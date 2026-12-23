import json

nb = json.load(open('causal_argumentation-main/causal_arg_with_tier.ipynb', encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    source = "".join(c.get('source', []))
    title = source.strip().split('\n')[0][:80] if source else ''
    print(f"Cell {i} ({c['cell_type']}): {title}")
