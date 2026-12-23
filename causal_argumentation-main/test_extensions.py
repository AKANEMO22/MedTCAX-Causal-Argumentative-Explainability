import networkx as nx
from itertools import combinations
import json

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

class AF:
    def __init__(self, arguments, attacks):
        self.arguments = list(arguments)
        self.attacks = set(attacks)

    def _attacks(self, A, B):
        return (A, B) in self.attacks

    def _attackers_of(self, x):
        return {a for (a, b) in self.attacks if b == x}

    def _range_of(self, S):
        attacked = {b for (a, b) in self.attacks if a in S}
        return set(S) | attacked

    def _is_conflict_free(self, S):
        return all((a, b) not in self.attacks for a in S for b in S if a != b)

    def _defends(self, S, x):
        for a in self._attackers_of(x):
            if not any(self._attacks(b, a) for b in S):
                return False
        return True

    def _is_admissible(self, S):
        if not self._is_conflict_free(S):
            return False
        return all(self._defends(S, x) for x in S)

    def _all_admissible_sets(self, limit_nodes=22):
        U = list(self.arguments)
        n = len(U)
        if n > limit_nodes:
            k = max(10, min(14, n // 2))
            def k_subsets(iterable, kmax):
                it = list(iterable)
                for r in range(kmax + 1):
                    for comb in combinations(it, r):
                        yield set(comb)
            candidates = k_subsets(U, k)
        else:
            candidates = (set(c) for r in range(n + 1) for c in combinations(U, r))
        return [S for S in candidates if self._is_admissible(S)]

    def semistable_extensions(self):
        adm = self._all_admissible_sets()
        if not adm:
            return []
        ranges = [(S, len(self._range_of(S))) for S in adm]
        max_range = max(sz for _, sz in ranges)
        return [S for S, sz in ranges if sz == max_range]

if __name__ == '__main__':
    apx_path = r'c:\Users\hachimi\Documents\GitHub\causal_argumentation_remake_DAP301m\causal_argumentation-main\outputs_breast_cancer\fci_experiment\framework.apx'
    args, atts = parse_apx(apx_path)
    af = AF(args, atts)
    
    # Analyze Component 1 only
    G = nx.DiGraph()
    G.add_nodes_from(args)
    G.add_edges_from(atts)
    UG = G.to_undirected()
    components = list(nx.connected_components(UG))
    c1_nodes = sorted(list(components[0]))
    print(f"Component 1 nodes: {c1_nodes}")
    
    c1_attacks = [(u, v) for u, v in atts if u in c1_nodes and v in c1_nodes]
    af_c1 = AF(c1_nodes, c1_attacks)
    
    exts = af_c1.semistable_extensions()
    print(f"Found {len(exts)} semistable extensions for Component 1")
    
    probs = {n: 0.0 for n in c1_nodes}
    if exts:
        for ext in exts:
            for n in ext:
                probs[n] += 1.0 / len(exts)
    
    for n, p in sorted(probs.items(), key=lambda x: -x[1]):
        print(f"{n}: {p:.4f}")
