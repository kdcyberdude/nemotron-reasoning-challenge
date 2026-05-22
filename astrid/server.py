#!/usr/bin/env python3
"""Dev server for Astrid — regenerates data.json on every request."""
import json
import os
import re
from collections import Counter, defaultdict
from http.server import HTTPServer, SimpleHTTPRequestHandler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(ROOT, "..", "dataset")
SOLVER_FILE = os.path.join(DATASET_DIR, "solver_dataset.jsonl")
PROBLEMS_DIR = os.path.join(DATASET_DIR, "problems")
FAILED_FILE = os.path.join(DATASET_DIR, "failed_predictions.jsonl")
REASONING_FILES = [
    os.path.join(DATASET_DIR, "reasoning_bit_manipulation_s1s3.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_gravity.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_unit_conversion.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_numeral.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_cipher.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_equation_numeric_deduce.jsonl"),
    os.path.join(DATASET_DIR, "reasoning_cryptarithm_deduce.jsonl"),
]
TOKEN_COUNTS_FILE = os.path.join(DATASET_DIR, "token_counts.json")


def build_data():
    failed = {}
    if os.path.exists(FAILED_FILE):
        with open(FAILED_FILE) as f:
            for line in f:
                d = json.loads(line)
                failed[d["id"]] = d.get("prediction", "")

    solvers = {}
    with open(SOLVER_FILE) as f:
        for line in f:
            d = json.loads(line)
            solvers[d["id"]] = d

    reasoning = {}
    for rfile in REASONING_FILES:
        if os.path.exists(rfile):
            with open(rfile) as f:
                for line in f:
                    d = json.loads(line)
                    reasoning[d["id"]] = d.get("reasoning_trace", "")

    token_counts = {}
    if os.path.exists(TOKEN_COUNTS_FILE):
        with open(TOKEN_COUNTS_FILE) as f:
            token_counts = json.load(f)

    problems = []
    for fname in os.listdir(PROBLEMS_DIR):
        if not fname.endswith(".jsonl"):
            continue
        pid = fname[:-6]
        with open(os.path.join(PROBLEMS_DIR, fname)) as f:
            prob = json.loads(f.readline())
        solver = solvers.get(pid, {})
        prediction = failed.get(pid)
        problems.append({
            "id": prob["id"],
            "category": prob["category"],
            "prompt": prob["prompt"],
            "answer": prob["answer"],
            "examples": prob.get("examples", []),
            "question": prob.get("question", ""),
            "solver": solver.get("python_solver", ""),
            "method": solver.get("method", ""),
            "verified": solver.get("verified", False),
            "failed": prediction is not None,
            "prediction": prediction if prediction is not None else None,
            "reasoning_trace": reasoning.get(pid, ""),
            "token_count": token_counts.get(pid, None),
        })

    problems.sort(key=lambda p: (p["category"], p["id"]))
    return problems


_3VAR_NAMED = {"AND", "OR", "XOR", "XNOR", "NAND", "NOR", "MAJ", "MINORITY"}
_3VAR_OP_NAMES = _3VAR_NAMED


def _pattern(expr: str) -> str:
    """Classify a Selected rule expression into a structural pattern ID."""
    e = expr.strip()
    if e == "C0":                      return "c0"
    if e == "C1":                      return "c1"
    if e == "default 1":               return "c1"
    if re.match(r"^I\d$", e):         return "id"
    if re.match(r"^NOT\d$", e):       return "not"
    if e.startswith("AND-NOT"):        return "andnot"
    if e.startswith("OR-NOT"):         return "ornot"
    if e.startswith("XOR-NOT"):        return "xornot"
    if re.match(r"^AND\d\d$", e):     return "and"
    if re.match(r"^OR\d\d$", e):      return "or"
    if re.match(r"^XOR\d\d$", e):     return "xor"
    if "(" in e:
        m = re.match(r"^(\w+)\(", e)
        if m:
            name = m.group(1)
            if name.startswith("fn"):  return "fn3_custom"
            if name in _3VAR_OP_NAMES: return f"fn3_{name.lower()}"
    return "fn3_custom"

_COMPLEXITY_LEVELS = [
    # (group_name, display_label, [family codes], complexity_int, description)
    ("constant",   "Constant",           ["C0", "C1"],                          1, "Output is fixed — no input needed"),
    ("identity",   "Identity (Copy)",    ["I"],                                 2, "Copy one input bit verbatim"),
    ("not",        "NOT (Invert)",        ["NOT"],                               3, "Flip one input bit"),
    ("binary_sym", "Binary symmetric",   ["AND", "OR", "XOR"],                  4, "Combine two input bits with a symmetric gate"),
    ("binary_asy", "Binary asymmetric",  ["AND-NOT", "OR-NOT", "XOR-NOT"],      5, "Gate where the second input is first inverted"),
    ("threevar",   "3-variable",         ["3VAR"],                              6, "Three-input truth table — most expressive"),
]

# family_code → (group_name, complexity)
_FAM_META = {}
for gname, _glabel, fams, cpx, _desc in _COMPLEXITY_LEVELS:
    for f in fams:
        _FAM_META[f] = (gname, cpx)


def _classify_rule(expr: str) -> tuple:
    """Return (group_name, family_code, detail) for a Selected rule expression."""
    expr = expr.strip()
    if expr in ("C0", "C1"):
        return ("constant", expr, expr)
    if expr == "default 1":
        return ("threevar", "3VAR", "default")
    if re.match(r"^I\d$", expr):
        return ("identity", "I", "I")
    if re.match(r"^NOT\d$", expr):
        return ("not", "NOT", "NOT")
    if expr.startswith("AND-NOT"):
        return ("binary_asy", "AND-NOT", "AND-NOT")
    if expr.startswith("OR-NOT"):
        return ("binary_asy", "OR-NOT", "OR-NOT")
    if expr.startswith("XOR-NOT"):
        return ("binary_asy", "XOR-NOT", "XOR-NOT")
    if re.match(r"^AND\d\d$", expr):
        return ("binary_sym", "AND", "AND")
    if re.match(r"^OR\d\d$", expr):
        return ("binary_sym", "OR", "OR")
    if re.match(r"^XOR\d\d$", expr):
        return ("binary_sym", "XOR", "XOR")
    # 3-var: has parentheses
    if "(" in expr:
        m = re.match(r"^(\w+)\(", expr)
        if m:
            name = m.group(1)
            if name.startswith("fn"):
                return ("threevar", "3VAR", "custom")
            elif name in _3VAR_NAMED:
                return ("threevar", "3VAR", name)
    return ("threevar", "3VAR", "custom")


def _extract_selected(trace: str) -> list:
    """Extract the 8 rule expressions from the Selected section."""
    lines = trace.split("\n")
    rules = []
    in_sel = False
    for line in lines:
        if line == "Selected":
            in_sel = True
            continue
        if in_sel:
            if not line or line.startswith("Applying") or line.startswith("I will"):
                break
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[0].isdigit():
                rules.append(parts[1])
    return rules


def build_op_tree():
    """Parse reasoning traces and return operation-tree statistics."""
    if not os.path.exists(REASONING_FILES[0]):
        return None

    # bit_counts[group][family][detail] = total bit slots
    bit_counts = defaultdict(lambda: defaultdict(Counter))
    # prob_counts[group][family] = set of problem IDs that use this family
    prob_counts = defaultdict(lambda: defaultdict(set))
    total_bits = 0
    total_problems = 0

    with open(REASONING_FILES[0]) as f:
        for line in f:
            d = json.loads(line)
            pid = d["id"]
            trace = d.get("reasoning_trace", "")
            rules = _extract_selected(trace)
            if len(rules) != 8:
                continue
            total_problems += 1
            for expr in rules:
                group, fam, detail = _classify_rule(expr)
                bit_counts[group][fam][detail] += 1
                prob_counts[group][fam].add(pid)
                total_bits += 1

    # Build D3-compatible hierarchy:
    # root → complexity-group nodes → family nodes → detail leaves
    #
    # "value" is only on leaves; D3 sums up the tree automatically.
    # We also attach "bits" and "problems" metadata for tooltips.

    group_nodes = []
    for gname, glabel, fams, cpx, gdesc in _COMPLEXITY_LEVELS:
        family_nodes = []
        for fam in fams:
            if fam not in bit_counts[gname]:
                continue
            detail_counts = bit_counts[gname][fam]
            fam_bits = sum(detail_counts.values())
            fam_probs = len(prob_counts[gname][fam])

            detail_nodes = [
                {
                    "name": det,
                    "value": cnt,
                    "bits": cnt,
                    "problems": fam_probs,
                }
                for det, cnt in sorted(detail_counts.items(), key=lambda x: -x[1])
                if cnt > 0
            ]

            if len(detail_nodes) == 1:
                # Collapse single-detail families into a flat leaf
                family_nodes.append({
                    "name": fam,
                    "value": fam_bits,
                    "bits": fam_bits,
                    "problems": fam_probs,
                })
            else:
                family_nodes.append({
                    "name": fam,
                    "bits": fam_bits,
                    "problems": fam_probs,
                    "children": detail_nodes,
                })

        if not family_nodes:
            continue

        group_bits = sum(n.get("bits", n.get("value", 0)) for n in family_nodes)
        group_probs = len(set.union(*[prob_counts[gname][f] for f in fams if f in prob_counts[gname]]))

        group_nodes.append({
            "name": glabel,
            "group": gname,
            "complexity": cpx,
            "description": gdesc,
            "bits": group_bits,
            "problems": group_probs,
            "children": family_nodes,
        })

    return {
        "total_bits": total_bits,
        "total_problems": total_problems,
        "tree": {
            "name": "All output bit rules",
            "bits": total_bits,
            "problems": total_problems,
            "children": group_nodes,
        },
    }


def build_expr_tree():
    """
    Build the merged expression tree across all bit-manipulation rules.

    Each output bit is computed by one expression:
        0 / 1               → constant leaf
        v                   → identity (copy one input bit)
        NOT(v)              → unary NOT
        AND/OR/XOR(v₁, v₂)  → binary gate, both args are raw input bits
        AND/OR/XOR(v₁,NOT(v₂)) → binary gate, second arg inverted
        fn(v₁, v₂, v₃)     → 3-variable truth table (named or custom)

    We abstract away WHICH input bits are used (v₁ could be in[3], in[7], …)
    and count how many bit-rules across all 1602 problems use each
    structural pattern.  Shared operator nodes accumulate counts.

    Returns a dict with keys:
        total_bits     – total number of bit rules (12816)
        total_problems – number of problems (1602)
        tree           – nested dict (D3-compatible hierarchy)
    """
    if not os.path.exists(REASONING_FILES[0]):
        return None

    # pattern_id → count of bit-slots using this pattern
    counts: Counter = Counter()
    # pattern_id → set of problem IDs that use this pattern
    prob_sets: dict = defaultdict(set)

    total_bits = 0
    total_problems = 0

    with open(REASONING_FILES[0]) as f:
        for line in f:
            d = json.loads(line)
            pid = d["id"]
            rules = _extract_selected(d.get("reasoning_trace", ""))
            if len(rules) != 8:
                continue
            total_problems += 1
            for expr in rules:
                pat = _pattern(expr)
                counts[pat] += 1
                prob_sets[pat].add(pid)
                total_bits += 1

    # ── Helpers ──────────────────────────────────────────────────────────────
    def var(subscript: str = "") -> dict:
        """A generic variable leaf (v₁, v₂, …)."""
        return {"name": f"v{subscript}", "type": "var"}

    def op(name: str, pat_id: str, children: list = None, label: str = "") -> dict:
        """An operator node with accumulated count."""
        c = counts.get(pat_id, 0)
        if not c:
            return None
        node = {
            "name": name,
            "type": "op",
            "count": c,
            "problems": len(prob_sets.get(pat_id, set())),
            "pattern": pat_id,
            "label": label or name,
        }
        if children:
            node["children"] = children
        return node

    def leaf(name: str, node_type: str, pat_id: str, label: str) -> dict:
        """A terminal leaf node (0, 1, or v for identity)."""
        c = counts.get(pat_id, 0)
        if not c:
            return None
        return {
            "name": name,
            "type": node_type,
            "count": c,
            "problems": len(prob_sets.get(pat_id, set())),
            "pattern": pat_id,
            "label": label,
        }

    def fn3(pat_id: str, fn_name: str) -> dict:
        c = counts.get(pat_id, 0)
        if not c:
            return None
        return {
            "name": fn_name,
            "type": "op3",
            "count": c,
            "problems": len(prob_sets.get(pat_id, set())),
            "pattern": pat_id,
            "label": fn_name,
            "children": [var("₁"), var("₂"), var("₃")],
        }

    # ── Assemble tree ─────────────────────────────────────────────────────────
    # The root has one child per unique structural pattern.
    # Patterns are ordered from simplest (leaf, no inputs) to most complex (3-var).
    children = []

    for node in [
        # Zero-input leaves
        leaf("0",  "const",    "c0", "Constant 0"),
        leaf("1",  "const",    "c1", "Constant 1"),
        leaf("v",  "var_leaf", "id", "Identity (copy input bit)"),
        # Unary
        op("NOT",  "not",  [var("")],                             "NOT(v)"),
        # Binary, second arg is a plain variable
        op("AND",  "and",  [var("₁"), var("₂")],                 "AND(v₁, v₂)"),
        op("OR",   "or",   [var("₁"), var("₂")],                 "OR(v₁, v₂)"),
        op("XOR",  "xor",  [var("₁"), var("₂")],                 "XOR(v₁, v₂)"),
        # Binary, second arg is inverted: decomposes as op(v₁, NOT(v₂))
        op("AND",  "andnot",
           [var("₁"), {"name": "NOT", "type": "op",
                       "count": counts.get("andnot", 0),
                       "problems": len(prob_sets.get("andnot", set())),
                       "label": "NOT", "children": [var("₂")]}],
           "AND(v₁, NOT(v₂))"),
        op("OR",   "ornot",
           [var("₁"), {"name": "NOT", "type": "op",
                       "count": counts.get("ornot", 0),
                       "problems": len(prob_sets.get("ornot", set())),
                       "label": "NOT", "children": [var("₂")]}],
           "OR(v₁, NOT(v₂))"),
        op("XOR",  "xornot",
           [var("₁"), {"name": "NOT", "type": "op",
                       "count": counts.get("xornot", 0),
                       "problems": len(prob_sets.get("xornot", set())),
                       "label": "NOT", "children": [var("₂")]}],
           "XOR(v₁, NOT(v₂))"),
        # Three-variable truth tables
        fn3("fn3_xor",      "XOR₃"),
        fn3("fn3_and",      "AND₃"),
        fn3("fn3_or",       "OR₃"),
        fn3("fn3_nand",     "NAND₃"),
        fn3("fn3_nor",      "NOR₃"),
        fn3("fn3_xnor",     "XNOR₃"),
        fn3("fn3_maj",      "MAJ"),
        fn3("fn3_minority", "MINORITY"),
        fn3("fn3_custom",   "fn*(v₁,v₂,v₃)"),
    ]:
        if node:
            children.append(node)

    return {
        "total_bits": total_bits,
        "total_problems": total_problems,
        "tree": {
            "name": "root",
            "type": "root",
            "count": total_bits,
            "problems": total_problems,
            "children": children,
        },
    }


def build_depth_tree():
    """
    Organize bit-manipulation expression rules by depth level:
        Depth 0 — Trivial:   constants (C0/C1) and identity copy
        Depth 1 — Single op: NOT, AND, OR, XOR, fn3  (one gate)
        Depth 2 — Compound:  AND-NOT, OR-NOT, XOR-NOT  (gate + nested NOT)
        Depth 3+— Synthetic: example compound expressions not in the dataset

    Returns a D3-compatible hierarchy plus a depth_distribution summary.
    """
    if not os.path.exists(REASONING_FILES[0]):
        return None

    counts: Counter = Counter()
    prob_sets: dict = defaultdict(set)
    total_bits = 0
    total_problems = 0

    with open(REASONING_FILES[0]) as f:
        for line in f:
            d = json.loads(line)
            pid = d["id"]
            rules = _extract_selected(d.get("reasoning_trace", ""))
            if len(rules) != 8:
                continue
            total_problems += 1
            for expr in rules:
                pat = _pattern(expr)
                counts[pat] += 1
                prob_sets[pat].add(pid)
                total_bits += 1

    # ── Pattern metadata: (depth, display_name, node_type, op_key) ──────────
    # op_key is used to pick the OP_COLOR in the frontend
    PAT_META = [
        # depth 0 — trivial
        ("c0",          0, "0",             "const",    ""),
        ("c1",          0, "1",             "const",    ""),
        ("id",          0, "v",             "var_leaf", ""),
        # depth 1 — single operator
        ("not",         1, "NOT(v)",        "op",       "NOT"),
        ("and",         1, "AND(v,v)",      "op",       "AND"),
        ("or",          1, "OR(v,v)",       "op",       "OR"),
        ("xor",         1, "XOR(v,v)",      "op",       "XOR"),
        ("fn3_custom",  1, "fn*(v,v,v)",    "op3",      "fn3"),
        ("fn3_xor",     1, "XOR₃(v,v,v)",  "op3",      "fn3"),
        ("fn3_and",     1, "AND₃(v,v,v)",  "op3",      "fn3"),
        ("fn3_or",      1, "OR₃(v,v,v)",   "op3",      "fn3"),
        ("fn3_xnor",    1, "XNOR₃(v,v,v)", "op3",      "fn3"),
        ("fn3_nand",    1, "NAND₃(v,v,v)", "op3",      "fn3"),
        ("fn3_nor",     1, "NOR₃(v,v,v)",  "op3",      "fn3"),
        ("fn3_maj",     1, "MAJ(v,v,v)",   "op3",      "fn3"),
        ("fn3_minority",1, "MIN(v,v,v)",   "op3",      "fn3"),
        # depth 2 — compound
        ("andnot",      2, "AND(v,NOT(v))", "op",       "AND"),
        ("ornot",       2, "OR(v,NOT(v))",  "op",       "OR"),
        ("xornot",      2, "XOR(v,NOT(v))", "op",       "XOR"),
    ]

    def _var(sub=""):
        return {"name": f"v{sub}", "type": "var"}

    def _not_child(pat_id):
        c = counts.get(pat_id, 0)
        return {
            "name": "NOT",
            "type": "op",
            "op_key": "NOT",
            "count": c,
            "problems": len(prob_sets.get(pat_id, set())),
            "label": "NOT",
            "children": [_var("₂")],
        }

    DEPTH_LABELS = {
        0: ("Trivial",         "Constants & direct copy — output is fixed or wired"),
        1: ("Single Operation","One gate applied to input bit(s)"),
        2: ("Compound",        "Two nested operations — a gate whose argument is itself a NOT"),
    }

    # ── Build depth groups ───────────────────────────────────────────────────
    depth_groups = {0: [], 1: [], 2: []}
    for pat_id, depth, display, ntype, op_key in PAT_META:
        c = counts.get(pat_id, 0)
        if not c:
            continue
        node = {
            "name": display,
            "type": ntype,
            "op_key": op_key,
            "count": c,
            "problems": len(prob_sets.get(pat_id, set())),
            "pattern": pat_id,
            "label": display,
        }
        # Attach structural children to depth-2 patterns (to show the nesting)
        if depth == 2:
            node["children"] = [_var("₁"), _not_child(pat_id)]
        depth_groups[depth].append(node)

    # Sort each group by count descending
    for g in depth_groups.values():
        g.sort(key=lambda n: -n["count"])

    # ── Depth distribution ───────────────────────────────────────────────────
    depth_dist = []
    group_nodes = []
    for depth in (0, 1, 2):
        pats = depth_groups[depth]
        label, desc = DEPTH_LABELS[depth]
        gc = sum(n["count"] for n in pats)
        pct = round(gc / total_bits * 100, 1) if total_bits else 0
        depth_dist.append({"depth": depth, "label": label, "count": gc, "pct": pct})
        group_nodes.append({
            "name": f"Depth {depth}",
            "type": "depth_group",
            "depth": depth,
            "count": gc,
            "pct": pct,
            "label": label,
            "description": desc,
            "children": pats,
        })

    # ── Synthetic depth-3+ examples (not in dataset) ─────────────────────────
    synth_examples = [
        {"expr": "NOT(AND(v,v))",            "ops": 2, "note": "NOT of AND  ≡  NAND style"},
        {"expr": "NOT(XOR(v,v))",            "ops": 2, "note": "NOT of XOR  ≡  XNOR style"},
        {"expr": "AND(NOT(v), v)",           "ops": 2, "note": "AND with first input inverted"},
        {"expr": "AND(NOT(v), NOT(v))",      "ops": 3, "note": "AND of two independent NOTs"},
        {"expr": "AND(v, AND(v,v))",         "ops": 2, "note": "3-way AND via nesting"},
        {"expr": "XOR(AND(v,v), OR(v,v))",   "ops": 3, "note": "XOR combining two binary gates"},
        {"expr": "OR(AND(v,v), XOR(v,v))",   "ops": 3, "note": "OR combining AND and XOR"},
        {"expr": "NOT(AND(v, NOT(v)))",       "ops": 3, "note": "NOT of the AND-NOT compound"},
        {"expr": "XOR(NOT(v), AND(v,v))",    "ops": 3, "note": "XOR of NOT and AND"},
        {"expr": "AND(OR(v,v), XOR(v,v))",   "ops": 3, "note": "AND of OR and XOR"},
    ]
    group_nodes.append({
        "name": "Depth 3+",
        "type": "depth_group_synthetic",
        "depth": 3,
        "count": 0,
        "pct": 0.0,
        "label": "Synthetic",
        "description": "Deeper compound expressions — not in dataset, generated synthetically",
        "synthetic": True,
        "examples": synth_examples,
        "children": [],
    })

    return {
        "total_bits": total_bits,
        "total_problems": total_problems,
        "max_dataset_depth": 2,
        "depth_distribution": depth_dist,
        "tree": {
            "name": "root",
            "type": "root",
            "count": total_bits,
            "problems": total_problems,
            "children": group_nodes,
        },
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def do_GET(self):
        if self.path == "/data.json" or self.path.startswith("/data.json?"):
            data = build_data()
            body = json.dumps(data, separators=(",", ":")).encode()
            self._send_json(body)
        elif self.path == "/op_tree_data.json":
            data = build_op_tree()
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(data, separators=(",", ":")).encode()
            self._send_json(body)
        elif self.path == "/op_expr_tree.json":
            data = build_expr_tree()
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(data, separators=(",", ":")).encode()
            self._send_json(body)
        elif self.path == "/op_depth_tree.json":
            data = build_depth_tree()
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(data, separators=(",", ":")).encode()
            self._send_json(body)
        else:
            super().do_GET()

    def _send_json(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(fmt % args)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8742))
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Astrid running at http://127.0.0.1:{port}")
    server.serve_forever()
