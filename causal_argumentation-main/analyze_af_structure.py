import networkx as nx
import sys
import re

def parse_apx(filepath):
    arguments = []
    attacks = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith('arg('):
                arg = line[4:-2]
                arguments.append(arg)
            elif line.startswith('att('):
                # att(src,dst).
                content = line[4:-2]
                # Since node names might contain commas, we can just find where it splits.
                # However, since the user nodes are known, we can check.
                # Or simply, the string is split into exactly two node names.
                # Since nodes might be "feature[a,b)" we can use regex or just match with known arguments
                pass
    # Two-pass parsing
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('att('):
                content = line[4:-2]
                best_src, best_dst = None, None
                for a1 in arguments:
                    if content.startswith(a1 + ','):
                        dst = content[len(a1)+1:]
                        if dst in arguments:
                            best_src, best_dst = a1, dst
                            break
                if best_src and best_dst:
                    attacks.append((best_src, best_dst))
    return arguments, attacks

def analyze(filepath):
    args, atts = parse_apx(filepath)
    print(f"Total arguments: {len(args)}")
    print(f"Total attacks (directed edges): {len(atts)}")
    
    G = nx.DiGraph()
    G.add_nodes_from(args)
    G.add_edges_from(atts)
    
    mutual = set()
    asym = set()
    for u, v in G.edges():
        if G.has_edge(v, u):
            mutual.add(tuple(sorted([u, v])))
        else:
            asym.add((u, v))
            
    print(f"Total mutual exclusivity edges (undirected pairs): {len(mutual)}")
    print(f"Total asymmetric (causal) edges: {len(asym)}")
    
    UG = G.to_undirected()
    components = list(nx.connected_components(UG))
    print(f"Total connected components: {len(components)}")
    
    sizes = [len(c) for c in components]
    print(f"Largest component size: {max(sizes) if sizes else 0}")
    print(f"Average component size: {sum(sizes)/len(sizes) if sizes else 0:.2f}")
    
    for i, c in enumerate(sorted(components, key=len, reverse=True)):
        if len(c) > 0: 
            print(f"Component {i+1} size: {len(c)}")
            print(f"  Nodes: {list(c)}")
            if i >= 4:
                break

if __name__ == '__main__':
    apx_path = r'c:\Users\hachimi\Documents\GitHub\causal_argumentation_remake_DAP301m\causal_argumentation-main\outputs_breast_cancer\fci_experiment\framework.apx'
    analyze(apx_path)
