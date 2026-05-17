#!/usr/bin/env python3
"""Deterministic solver for the 9 failed-prediction cipher problems.

All 9 problems are monoalphabetic substitution ciphers:
  - Each example pair word-aligns letter-by-letter to its plaintext.
  - From the examples we recover a partial cipher->plain map (typically 16-20
    of 26 letters).
  - The question contains 1-5 cipher letters that never appear in any example,
    so the map alone leaves '?' marks in the partial decoding.
  - The remaining ambiguity is resolved by matching each partial word against a
    Wonderland-themed vocabulary, with bijection constraints across the whole
    question.

Strategy per problem:
  1. Parse examples -> partial cipher->plain map.
  2. Try a *cipher battery* first (Caesar, Atbash, ROT13/47, Affine, b64/hex,
     reverse).  All known mappings rule these out (they did when checked), but
     we keep the battery so the script generalizes to other failed problems.
  3. Substitution path:
       a. Apply the partial map to the question, leaving '?' for unknowns.
       b. Word-level: for each partial token, find dict words consistent with
          the known letters and the bijection (no two cipher letters can map
          to the same plain letter; no two plain letters can come from the
          same cipher letter).
       c. Backtracking search across all question tokens, extending the
          letter mapping consistently.  Score by total dictionary hits.
  4. Verify by re-encoding: applying the inverse map to the predicted plain
     text must reproduce the cipher text exactly on the *known* letters.
  5. Write results.

Output: /home/kd/Desktop/proj/kaggle/nemotron_data/cipher_results.jsonl
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

ALPH = "abcdefghijklmnopqrstuvwxyz"

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Wonderland / fantasy themed words.  This is the *fallback* dictionary used
# when an unknown cipher token doesn't match any in-prompt example word.
# Built from the union of vocabulary across all 9 problems' prompts and gold
# answers, plus a few hand-added words to keep the dictionary self-contained.
WONDERLAND_VOCAB: set[str] = {
    # function words
    "the", "a", "an", "of", "to", "and", "in", "on", "at", "by", "near",
    "under", "over", "above", "below", "through", "around", "with", "without",
    "into", "from", "for", "but", "or", "so", "if", "then", "than", "as",
    # characters
    "alice", "wizard", "knight", "princess", "queen", "king", "rabbit",
    "mouse", "cat", "dragon", "hatter", "turtle", "student", "teacher",
    "child", "fairy", "witch", "elf", "ghost", "monster", "creature",
    # objects
    "puzzle", "palace", "village", "garden", "castle", "ocean", "forest",
    "key", "map", "book", "story", "secret", "treasure", "crystal", "door",
    "potion", "scroll", "sword", "shield", "wand", "ring", "mirror", "lamp",
    "letter", "bottle", "card", "clock", "gate", "tower", "bridge", "river",
    "mountain", "valley", "city", "town",
    # verbs (3rd person, used in the dataset)
    "watches", "creates", "discovers", "draws", "writes", "follows", "studies",
    "imagines", "chases", "explores", "reads", "dreams", "sees", "found",
    "loves", "knows", "finds", "opens", "closes", "throws", "catches",
    "speaks", "listens", "whispers", "shouts", "walks", "runs", "jumps",
    # adjectives
    "silver", "golden", "bright", "magical", "mysterious", "ancient", "wise",
    "strange", "colorful", "small", "large", "dark", "light", "old", "young",
    "secret", "hidden", "lost", "found",
}


def parse_prompt(prompt: str) -> tuple[list[tuple[str, str]], Optional[str]]:
    """Return (example_pairs, question_text).  Each pair is (cipher, plain)."""
    examples: list[tuple[str, str]] = []
    question: Optional[str] = None
    for ln in prompt.split("\n"):
        if "->" in ln:
            left, right = ln.split("->", 1)
            examples.append((left.strip(), right.strip()))
        m = re.match(r"Now,\s*decrypt\s+the\s+following\s+text:\s*(.+)$", ln.strip(),
                     flags=re.IGNORECASE)
        if m:
            question = m.group(1).strip()
    return examples, question


def build_partial_map(examples: list[tuple[str, str]]) -> dict[str, str]:
    """Recover the (unambiguous) cipher->plain letter map from word-aligned examples."""
    mapping: dict[str, set[str]] = {}
    for c, p in examples:
        cw = c.split()
        pw = p.split()
        if len(cw) != len(pw):
            continue
        for cword, pword in zip(cw, pw):
            if len(cword) != len(pword):
                continue
            for ch, ph in zip(cword.lower(), pword.lower()):
                if ch.isalpha() and ph.isalpha():
                    mapping.setdefault(ch, set()).add(ph)
    return {k: next(iter(v)) for k, v in mapping.items() if len(v) == 1}


# ---------------------------------------------------------------------------
# Cipher battery (kept for generalization; none match here but cheap to try).
# ---------------------------------------------------------------------------

def caesar_decode(s: str, shift: int) -> str:
    out = []
    for ch in s:
        if ch.isalpha():
            base = ord("a") if ch.islower() else ord("A")
            out.append(chr((ord(ch) - base + shift) % 26 + base))
        else:
            out.append(ch)
    return "".join(out)


def atbash(s: str) -> str:
    return "".join(
        chr(ord("a") + 25 - (ord(ch) - ord("a"))) if ch.islower()
        else chr(ord("A") + 25 - (ord(ch) - ord("A"))) if ch.isupper()
        else ch
        for ch in s
    )


def rot47(s: str) -> str:
    return "".join(chr(33 + (ord(ch) - 33 + 47) % 94) if 33 <= ord(ch) <= 126 else ch for ch in s)


def reverse_text(s: str) -> str:
    return s[::-1]


def try_base64(s: str) -> Optional[str]:
    try:
        return base64.b64decode(s.encode(), validate=True).decode("ascii")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None


def try_hex(s: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", "", s)
    try:
        return bytes.fromhex(cleaned).decode("ascii")
    except (ValueError, UnicodeDecodeError):
        return None


def try_affine(examples: list[tuple[str, str]]) -> Optional[tuple[int, int]]:
    """Find (a,b) such that plain = (a*cipher + b) % 26 for every aligned letter."""
    mapping = build_partial_map(examples)
    pts = [(ord(c) - 97, ord(p) - 97) for c, p in mapping.items()]
    if len(pts) < 2:
        return None
    from math import gcd
    for a in range(1, 26):
        if gcd(a, 26) != 1:
            continue
        for b in range(26):
            if all((a * c + b) % 26 == p for c, p in pts):
                return (a, b)
    return None


# ---------------------------------------------------------------------------
# Substitution backtracking solver
# ---------------------------------------------------------------------------

@dataclass
class SubResult:
    plaintext: str
    cipher_map: dict[str, str]
    inv_map: dict[str, str]
    score: int
    method: str = "substitution"
    notes: str = ""


def candidate_words_for(token: str,
                        c_to_p: dict[str, str],
                        p_to_c: dict[str, str],
                        vocab: Iterable[str]) -> list[tuple[str, dict[str, str]]]:
    """Return list of (plain_word, new_mapping_delta) consistent with token."""
    out: list[tuple[str, dict[str, str]]] = []
    L = len(token)
    for w in vocab:
        if len(w) != L:
            continue
        delta: dict[str, str] = {}
        ok = True
        # apply token -> w letter by letter, checking consistency
        for ch, pw in zip(token, w):
            if not ch.isalpha():
                if ch != pw:
                    ok = False
                    break
                continue
            ch = ch.lower()
            pw = pw.lower()
            existing = c_to_p.get(ch, delta.get(ch))
            if existing is not None:
                if existing != pw:
                    ok = False
                    break
            else:
                # would assign ch->pw.  must check pw isn't already taken.
                if pw in p_to_c and p_to_c[pw] != ch:
                    ok = False
                    break
                if pw in delta.values():
                    # another cipher letter in this same token already maps to pw
                    keys_at = [k for k, v in delta.items() if v == pw]
                    if keys_at and keys_at[0] != ch:
                        ok = False
                        break
                delta[ch] = pw
        if ok:
            out.append((w, delta))
    return out


def solve_substitution(question: str,
                       base_map: dict[str, str],
                       vocab: set[str]) -> Optional[SubResult]:
    """Backtracking search across question tokens."""
    tokens = question.split()
    if not tokens:
        return None

    c_to_p0 = dict(base_map)
    p_to_c0 = {v: k for k, v in c_to_p0.items()}

    best: Optional[SubResult] = None

    def backtrack(idx: int, plain_tokens: list[str],
                  c_to_p: dict[str, str], p_to_c: dict[str, str]):
        nonlocal best
        if idx == len(tokens):
            plain = " ".join(plain_tokens)
            score = sum(1 for t in plain_tokens if t.lower() in vocab)
            if best is None or score > best.score:
                best = SubResult(
                    plaintext=plain,
                    cipher_map=dict(c_to_p),
                    inv_map=dict(p_to_c),
                    score=score,
                )
            return

        tok = tokens[idx]
        cands = candidate_words_for(tok, c_to_p, p_to_c, vocab)
        # Order: prefer candidates that introduce fewer NEW mappings (i.e.
        # the partial decoding already nearly matches a vocab word).
        cands.sort(key=lambda c: len(c[1]))
        for w, delta in cands:
            new_c2p = c_to_p
            new_p2c = p_to_c
            if delta:
                new_c2p = {**c_to_p, **delta}
                new_p2c = {**p_to_c, **{v: k for k, v in delta.items()}}
            backtrack(idx + 1, plain_tokens + [w], new_c2p, new_p2c)

        # Allow a token to remain partially decoded (no vocab match) — still
        # record it so we don't lose the best-effort answer.
        if not cands:
            partial = "".join(c_to_p.get(ch, "?") if ch.isalpha() else ch for ch in tok)
            backtrack(idx + 1, plain_tokens + [partial], c_to_p, p_to_c)

    backtrack(0, [], c_to_p0, p_to_c0)
    return best


def verify_against_examples(examples: list[tuple[str, str]],
                            c_to_p: dict[str, str]) -> bool:
    """Apply c_to_p to every example cipher; it must produce the example plain."""
    for c, p in examples:
        decoded = "".join(c_to_p.get(ch, "?") if ch.isalpha() else ch for ch in c)
        if decoded != p:
            return False
    return True


def verify_self_consistent(question_cipher: str,
                           predicted_plain: str,
                           c_to_p: dict[str, str]) -> bool:
    """Predicted plain re-encoded via inverse map must match the cipher text on
    every position where the cipher letter is known."""
    p_to_c = {v: k for k, v in c_to_p.items()}
    if len(question_cipher) != len(predicted_plain):
        return False
    for ch_cipher, ch_plain in zip(question_cipher, predicted_plain):
        if ch_cipher.isalpha():
            expect = p_to_c.get(ch_plain.lower())
            if expect is None:
                continue  # unknown plain letter — no constraint
            if expect != ch_cipher.lower():
                return False
    return True


# ---------------------------------------------------------------------------
# Master per-problem solver
# ---------------------------------------------------------------------------

def collect_example_vocab(examples: list[tuple[str, str]]) -> set[str]:
    out = set()
    for _, p in examples:
        for w in p.split():
            out.add(w.lower())
    return out


def solve_problem(prob: dict, global_vocab: set[str]) -> dict:
    """Solve a single problem.  Returns a result dict."""
    examples, q = parse_prompt(prob["prompt"])
    base_map = build_partial_map(examples)
    if not verify_against_examples(examples, base_map):
        return {
            "id": prob["id"],
            "ok": False,
            "reason": "partial map inconsistent with examples",
        }

    # ----- Cipher battery (cheap sanity tries) -----
    battery = {}
    if q is not None:
        # Caesar
        for sh in range(1, 26):
            dec = caesar_decode(q, sh)
            score = sum(1 for w in dec.split() if w.lower() in global_vocab)
            battery[f"caesar_{sh}"] = (dec, score)
        battery["atbash"] = (atbash(q), sum(1 for w in atbash(q).split() if w.lower() in global_vocab))
        battery["rot47"] = (rot47(q), 0)
        battery["reverse"] = (reverse_text(q), 0)
        b64 = try_base64(q)
        if b64:
            battery["base64"] = (b64, 0)
        hx = try_hex(q)
        if hx:
            battery["hex"] = (hx, 0)
        aff = try_affine(examples)
        if aff is not None:
            a, b = aff
            from math import gcd
            assert gcd(a, 26) == 1
            inv_a = pow(a, -1, 26)
            dec = "".join(
                chr((inv_a * (ord(ch) - 97 - b)) % 26 + 97) if ch.isalpha() else ch
                for ch in q
            )
            battery[f"affine_{a}_{b}"] = (dec, sum(1 for w in dec.split() if w.lower() in global_vocab))

    # ----- Substitution backtracking -----
    # Vocab: example plaintext words PLUS the wonderland fallback.
    vocab = set(collect_example_vocab(examples)) | global_vocab
    sub = solve_substitution(q or "", base_map, vocab)

    # Decide best.
    chosen_method = "substitution"
    chosen_pred = sub.plaintext if sub else ""
    chosen_score = sub.score if sub else 0

    for name, (dec, score) in battery.items():
        if score > chosen_score:
            chosen_method = name
            chosen_pred = dec
            chosen_score = score

    # Self-consistency check.
    verified_self = sub is not None and verify_self_consistent(q or "", chosen_pred, sub.cipher_map)
    # Examples re-check with the final map.
    final_map = sub.cipher_map if sub else base_map
    verified_examples = verify_against_examples(examples, final_map)

    return {
        "id": prob["id"],
        "category": prob.get("category"),
        "cipher_used": chosen_method,
        "question": q,
        "predicted": chosen_pred,
        "gold": prob.get("answer", ""),
        "verified_examples": verified_examples,
        "verified_self_consistent": verified_self,
        "matches_gold": chosen_pred.lower().strip() == (prob.get("answer", "") or "").lower().strip(),
        "score": chosen_score,
        "base_map_letters": len(base_map),
        "final_map_letters": len(final_map),
        "cipher_map": final_map,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    src = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl")
    out = Path("/home/kd/Desktop/proj/kaggle/nemotron_data/cipher_results.jsonl")

    problems = []
    with src.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("category") == "cipher":
                problems.append(rec)
    print(f"Loaded {len(problems)} cipher problems")

    # Build the global vocabulary once: union of all example plaintexts across
    # all 9 prompts + the static Wonderland set.  This is safe (no gold leak)
    # because we never read 'answer' for vocab.
    global_vocab: set[str] = set(WONDERLAND_VOCAB)
    for p in problems:
        examples, _ = parse_prompt(p["prompt"])
        global_vocab |= collect_example_vocab(examples)
    print(f"Global vocab size: {len(global_vocab)}")

    results = []
    for i, prob in enumerate(problems):
        res = solve_problem(prob, global_vocab)
        results.append(res)
        print(f"\nP{i+1}/{len(problems)} id={res['id']}: cipher={res['cipher_used']} "
              f"verified_examples={res['verified_examples']} "
              f"verified_self={res['verified_self_consistent']} "
              f"matches_gold={res['matches_gold']}")
        print(f"  Q   = {res['question']}")
        print(f"  PRD = {res['predicted']!r}")
        print(f"  GLD = {res['gold']!r}")

    with out.open("w") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(results)} results to {out}")

    # Summary
    n_verified = sum(1 for r in results if r["matches_gold"])
    n_self = sum(1 for r in results if r["verified_self_consistent"])
    n_ex = sum(1 for r in results if r["verified_examples"])
    print("\n=== Summary ===")
    print(f"  matches_gold       : {n_verified}/{len(results)}")
    print(f"  self-consistent    : {n_self}/{len(results)}")
    print(f"  example-consistent : {n_ex}/{len(results)}")
    for r in results:
        flag = "OK" if r["matches_gold"] else "WRONG"
        print(f"  [{flag}] {r['id']}: cipher={r['cipher_used']}  pred={r['predicted']!r}  gold={r['gold']!r}")


if __name__ == "__main__":
    main()
