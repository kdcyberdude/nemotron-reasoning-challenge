#!/usr/bin/env python3
"""Replace sigma_embed cipher entries in solver_dataset.jsonl with derive-from-examples solver."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SOLVER_DATASET = os.path.join(ROOT, "solver_dataset.jsonl")

NEW_SOLVER = '''def solve(question: str, examples: list) -> str:
    _vocab = "above alice ancient around beyond bird book bright castle cat cave chases clever colorful creates crystal curious dark discovers door dragon draws dreams explores follows forest found garden golden hatter hidden imagines in inside island key king knight library magical map message mirror mountain mouse mysterious near ocean palace potion princess puzzle queen rabbit reads school secret sees silver story strange student studies teacher the through tower treasure turtle under valley village watches wise wizard wonderland writes".split()
    _vbl = {}
    for _w in _vocab:
        _vbl.setdefault(len(_w), []).append(_w)
    c2p, p2c = {}, {}
    for ex in examples:
        for cw, pw in zip(ex["input_value"].split(), ex["output_value"].split()):
            for cc, pc in zip(cw, pw):
                c2p[cc] = pc; p2c[pc] = cc
    def _cands(qw, partial):
        r = []
        for vw in _vbl.get(len(partial), []):
            ok = True; loc = {}
            for k, (pp, vp) in enumerate(zip(partial, vw)):
                cc = qw[k]
                if pp is not None:
                    if pp != vp: ok = False; break
                else:
                    if cc in loc and loc[cc] != vp: ok = False; break
                    if vp in p2c and p2c[vp] != cc: ok = False; break
                    loc[cc] = vp
            if ok: r.append(vw)
        return r
    q_words = question.split()
    slots, deferred = {}, []
    for i, qw in enumerate(q_words):
        partial = [c2p.get(c) for c in qw]
        if all(p is not None for p in partial):
            slots[i] = "".join(partial)
        else:
            deferred.append((i, qw, partial))
    changed = True
    while changed and deferred:
        changed = False; still = []
        for i, qw, partial in deferred:
            cands = _cands(qw, partial)
            if len(cands) == 1:
                slots[i] = cands[0]
                for cc, pc in zip(qw, cands[0]):
                    if cc not in c2p: c2p[cc] = pc; p2c[pc] = cc
                still = [(ii, dw, [c2p.get(c, p) for c, p in zip(dw, dp)]) for ii, dw, dp in still]
                changed = True
            else:
                still.append((i, qw, partial))
        deferred = still
    return " ".join(slots[i] for i in range(len(q_words))) if len(slots) == len(q_words) else ""
'''

updated = replaced = 0
out_lines = []
with open(SOLVER_DATASET) as f:
    for line in f:
        record = json.loads(line)
        if record.get("method") == "sigma_embed":
            record["python_solver"] = NEW_SOLVER
            record["method"] = "cipher_derive"
            replaced += 1
        out_lines.append(json.dumps(record))
        updated += 1

with open(SOLVER_DATASET, "w") as f:
    f.write("\n".join(out_lines) + "\n")

print(f"Updated {updated} total records, replaced {replaced} sigma_embed → cipher_derive")
