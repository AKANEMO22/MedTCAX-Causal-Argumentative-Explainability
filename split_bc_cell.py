import json

path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the Breast Cancer giant cell
target_index = -1
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        if '# ── Step A: BAF feature-level aggregation ──' in source and '# ── Step E: Bar Chart Visualization ──' in source:
            target_index = i
            break

if target_index != -1:
    old_cell = nb['cells'][target_index]
    source = "".join(old_cell['source'])
    
    # Split the source string
    part1_end = source.find('# ── Step B: Load SHAP & LIME rankings ──')
    part2_end = source.find('    # ── Step E: Bar Chart Visualization ──')
    
    if part1_end != -1 and part2_end != -1:
        source_part1 = source[:part1_end]
        source_part2 = source[part1_end:part2_end]
        source_part3 = source[part2_end:]
        
        # Create new cells
        def make_cell(src):
            c = dict(old_cell)
            # Reformat to list of lines with newlines
            lines = [line + ('\n' if i < len(src.split('\n'))-1 and not line.endswith('\n') else '') for i, line in enumerate(src.split('\n'))]
            c['source'] = lines
            c['outputs'] = [] # Clear outputs
            c['execution_count'] = None
            return c
            
        cell1 = make_cell(source_part1)
        cell2 = make_cell(source_part2)
        cell3 = make_cell(source_part3)
        
        # Replace the old cell with the 3 new cells
        nb['cells'] = nb['cells'][:target_index] + [cell1, cell2, cell3] + nb['cells'][target_index+1:]
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        print("Successfully split the Breast Cancer cell into 3 cells.")
    else:
        print("Could not find split points.")
else:
    print("Could not find the target Breast Cancer cell.")
