import networkx as nx
import os

def parse_apx(filepath):
    arguments = []
    attacks = []
    if not os.path.exists(filepath):
        return arguments, attacks
        
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith('arg('):
                arg = line[4:-2]
                arguments.append(arg)
                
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

def get_metrics(filepath):
    args, atts = parse_apx(filepath)
    if not args: return None
    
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
            
    UG = G.to_undirected()
    components = list(nx.connected_components(UG))
    sizes = [len(c) for c in components]
    
    n = len(args)
    m_causal = len(asym)
    n_comp = len(components)
    max_comp = max(sizes) if sizes else 0
    avg_deg = sum(dict(G.degree()).values()) / n if n > 0 else 0
    limit_nodes = 'Yes' if n > 22 else 'No'
    
    return {
        'n_args': n,
        'm_causal': m_causal,
        'n_comp': n_comp,
        'max_comp': max_comp,
        'avg_deg': avg_deg,
        'limit': limit_nodes
    }

if __name__ == '__main__':
    base_dir = r'c:\Users\hachimi\Documents\GitHub\causal_argumentation_remake_DAP301m\causal_argumentation-main'
    breast = os.path.join(base_dir, r'outputs_breast_cancer\fci_experiment\framework.apx')
    heart = os.path.join(base_dir, r'outputs_heart_disease\fci_experiment\framework.apx')
    
    m_breast = get_metrics(breast)
    m_heart = get_metrics(heart)
    
    print("| Metric | Heart | Breast |")
    print("|---|---|---|")
    if m_heart and m_breast:
        print(f"| Number of arguments | {m_heart['n_args']} | {m_breast['n_args']} |")
        print(f"| Number of causal edges | {m_heart['m_causal']} | {m_breast['m_causal']} |")
        print(f"| Number of connected components | {m_heart['n_comp']} | {m_breast['n_comp']} |")
        print(f"| Largest component size | {m_heart['max_comp']} | {m_breast['max_comp']} |")
        print(f"| Average degree | {m_heart['avg_deg']:.2f} | {m_breast['avg_deg']:.2f} |")
        print(f"| limit_nodes activated? | {m_heart['limit']} | {m_breast['limit']} |")
    else:
        print("Missing files")
