import json

path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Print the BAF class and AF class definitions
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    source = "".join(cell.get('source', []))
    if 'class BAF:' in source or 'class AF:' in source or 'def compute_extensions_probability' in source:
        print(f"=== CELL {i} ===")
        print(source)
        print("\n\n")
