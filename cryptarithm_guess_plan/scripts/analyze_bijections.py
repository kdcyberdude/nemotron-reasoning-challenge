"""Step 2 + Step 3: Analyze the enumerated bijections.

Reads cryptarithm_guess_plan/data/gold_bijections.jsonl and computes:
  1. For each puzzle with hits: features of the gold-matching bijection(s).
  2. Compares these features across puzzles to find systematic patterns.

Heuristic candidates to test:
  - lex_first_seen: mapping[first_seen[i]] = i
  - lex_first_seen_rev: mapping[first_seen[i]] = 9-i
  - ascii_sorted: mapping[sorted_syms[i]] = i (ASCII sort of all syms)
  - ascii_sorted_rev: mapping[sorted_syms[i]] = 9-i
  - freq_low_to_digit: most-frequent symbol gets digit 0 (or 1, 9, etc.)
  - freq_high_to_digit: most-frequent symbol gets digit 9
  - lex_first_seen_minus_1: mapping[first_seen[i]] = i+1 (so first sym is 1, not 0)
  - position_minus_1: like first_seen but skip digit 0 (so first sym=1, second=2, ...)

For each heuristic h and each puzzle:
  - Compute the predicted bijection from puzzle structure
  - Check if it matches ANY gold-matching bijection enumerated
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_data():
    rows = []
    for line in open("cryptarithm_guess_plan/data/gold_bijections.jsonl"):
        rows.append(json.loads(line))
    return rows


# ---------------------- Bijection heuristics ----------------------

def heuristic_lex_first_seen(first_seen):
    """mapping[first_seen[i]] = i"""
    return {sym: i for i, sym in enumerate(first_seen[:10])}


def heuristic_lex_first_seen_rev(first_seen):
    """mapping[first_seen[i]] = 9-i (descending)"""
    return {sym: 9 - i for i, sym in enumerate(first_seen[:10])}


def heuristic_lex_first_seen_offset(first_seen, offset):
    """mapping[first_seen[i]] = (i + offset) % 10"""
    return {sym: (i + offset) % 10 for i, sym in enumerate(first_seen[:10])}


def heuristic_ascii_sorted(symbols):
    return {sym: i for i, sym in enumerate(sorted(symbols)[:10])}


def heuristic_ascii_sorted_rev(symbols):
    return {sym: 9 - i for i, sym in enumerate(sorted(symbols)[:10])}


def heuristic_freq_asc(freq):
    """Symbols sorted by frequency ascending → digit 0..9."""
    syms = sorted(freq.keys(), key=lambda s: (freq[s], s))
    return {sym: i for i, sym in enumerate(syms[:10])}


def heuristic_freq_desc(freq):
    """Symbols sorted by frequency descending → digit 0..9."""
    syms = sorted(freq.keys(), key=lambda s: (-freq[s], s))
    return {sym: i for i, sym in enumerate(syms[:10])}


def all_heuristics(row):
    """Return dict: heuristic_name -> predicted bijection."""
    first_seen = row["first_seen"]
    freq = row["symbol_freq"]
    symbols = list(freq.keys())
    h = {}
    # Offsets: testing whether the first symbol gets digit 0, 1, etc.
    for offset in range(10):
        h[f"lex_first_seen_offset_{offset}"] = heuristic_lex_first_seen_offset(first_seen, offset)
    h["lex_first_seen_rev"] = heuristic_lex_first_seen_rev(first_seen)
    # ASCII sort heuristics
    h["ascii_sorted"] = heuristic_ascii_sorted(symbols)
    h["ascii_sorted_rev"] = heuristic_ascii_sorted_rev(symbols)
    # Frequency heuristics
    h["freq_asc"] = heuristic_freq_asc(freq)
    h["freq_desc"] = heuristic_freq_desc(freq)
    # Frequency tiebreak by first_seen order
    syms_by_freq_asc_then_first = sorted(symbols,
        key=lambda s: (freq[s], first_seen.index(s) if s in first_seen else 1000))
    h["freq_asc_then_first_seen"] = {sym: i for i, sym in enumerate(syms_by_freq_asc_then_first[:10])}
    syms_by_freq_desc_then_first = sorted(symbols,
        key=lambda s: (-freq[s], first_seen.index(s) if s in first_seen else 1000))
    h["freq_desc_then_first_seen"] = {sym: i for i, sym in enumerate(syms_by_freq_desc_then_first[:10])}
    return h


def matches(predicted: dict, gold: dict) -> bool:
    """Check if predicted bijection equals gold (only on common keys)."""
    if not predicted or not gold:
        return False
    keys_p = set(predicted.keys())
    keys_g = set(gold.keys())
    if keys_p != keys_g:
        # If predicted has all of gold's keys (subset), check those
        if not keys_g.issubset(keys_p):
            return False
    for sym in gold:
        if predicted.get(sym) != gold[sym]:
            return False
    return True


def matches_any_hit(predicted: dict, hits: list) -> tuple[bool, int]:
    """Check if predicted matches any of the hits' mappings."""
    for i, hit in enumerate(hits):
        if matches(predicted, hit["mapping"]):
            return True, i
    return False, -1


# ---------------------- Bijection-property analysis ----------------------

def analyze_bijection_features(mapping, first_seen, freq):
    """Compute features of a bijection vs. puzzle structure."""
    syms_in_mapping = set(mapping.keys())

    # Lex feature: how many first_seen[i] have mapping[sym] = i?
    lex_match_count = 0
    for i, sym in enumerate(first_seen[:10]):
        if sym in mapping and mapping[sym] == i:
            lex_match_count += 1

    # ASCII feature
    sorted_syms = sorted(syms_in_mapping)
    ascii_match_count = 0
    for i, sym in enumerate(sorted_syms[:10]):
        if mapping[sym] == i:
            ascii_match_count += 1

    # Frequency feature: digit assigned to most-frequent symbol
    most_freq_sym = max(freq.keys(), key=lambda s: freq[s])
    digit_of_most_freq = mapping.get(most_freq_sym)
    least_freq_sym = min(freq.keys(), key=lambda s: freq[s])
    digit_of_least_freq = mapping.get(least_freq_sym)

    # First-seen feature: digit assigned to first seen
    digit_of_first_seen = mapping.get(first_seen[0]) if first_seen else None
    digit_of_last_seen = mapping.get(first_seen[-1]) if first_seen else None

    # First-position-of-each-operand: which digits do they get?
    # We don't have direct access to the parsed operands here.

    return {
        "lex_match_count": lex_match_count,
        "ascii_match_count": ascii_match_count,
        "digit_of_most_freq": digit_of_most_freq,
        "digit_of_least_freq": digit_of_least_freq,
        "digit_of_first_seen": digit_of_first_seen,
        "digit_of_last_seen": digit_of_last_seen,
        "n_syms": len(mapping),
    }


# ---------------------- Main analysis ----------------------

def main():
    rows = load_data()
    print(f"Loaded {len(rows)} puzzles.")
    rows_with_hits = [r for r in rows if r.get("n_hits", 0) > 0]
    print(f"With gold-matching hits: {len(rows_with_hits)}")

    # ---- Per-row heuristic check ----
    heuristic_hit_counts = Counter()
    heuristic_hit_examples = defaultdict(list)
    heuristic_partial_match = defaultdict(list)  # for each heuristic, count partial match scores

    for row in rows_with_hits:
        hits = row["all_hits"]
        heuristics = all_heuristics(row)
        for hname, predicted in heuristics.items():
            matched, idx = matches_any_hit(predicted, hits)
            if matched:
                heuristic_hit_counts[hname] += 1
                if len(heuristic_hit_examples[hname]) < 5:
                    heuristic_hit_examples[hname].append(row["id"])
            # Compute partial match: how many keys match best across hits
            best_match = 0
            for hit in hits:
                count = sum(1 for k in hit["mapping"] if k in predicted and predicted[k] == hit["mapping"][k])
                best_match = max(best_match, count)
            heuristic_partial_match[hname].append((row["id"], best_match, len(hits[0]["mapping"]) if hits else 0))

    print()
    print("Heuristic hit rates (across puzzles with any gold-matching bijection):")
    print(f"{'Heuristic':<40} {'Hits':>6} {'Rate':>7}")
    n = len(rows_with_hits)
    for hname, c in sorted(heuristic_hit_counts.items(), key=lambda x: -x[1]):
        rate = 100 * c / n if n else 0
        print(f"{hname:<40} {c:>6} {rate:>6.1f}%  examples: {', '.join(heuristic_hit_examples[hname])}")

    print()
    print("Partial-match averages (avg #keys that match the best gold bijection / total keys):")
    print(f"{'Heuristic':<40} {'AvgMatch':>10} {'AvgMatchRate':>14}")
    for hname in sorted(heuristic_partial_match.keys()):
        matches_list = heuristic_partial_match[hname]
        if not matches_list:
            continue
        avg_match = sum(m for _, m, _ in matches_list) / len(matches_list)
        avg_rate = sum(m / t if t else 0 for _, m, t in matches_list) / len(matches_list)
        print(f"{hname:<40} {avg_match:>10.2f} {avg_rate*100:>13.1f}%")

    # ---- Feature aggregates ----
    print()
    print("Feature aggregates across gold-matching bijections:")
    digit_of_most_freq = Counter()
    digit_of_least_freq = Counter()
    digit_of_first_seen = Counter()
    digit_of_last_seen = Counter()
    lex_match_counts = []
    ascii_match_counts = []

    for row in rows_with_hits:
        for hit in row["all_hits"]:
            mapping = hit["mapping"]
            feats = analyze_bijection_features(mapping, row["first_seen"], row["symbol_freq"])
            digit_of_most_freq[feats["digit_of_most_freq"]] += 1
            digit_of_least_freq[feats["digit_of_least_freq"]] += 1
            digit_of_first_seen[feats["digit_of_first_seen"]] += 1
            digit_of_last_seen[feats["digit_of_last_seen"]] += 1
            lex_match_counts.append(feats["lex_match_count"])
            ascii_match_counts.append(feats["ascii_match_count"])

    print()
    print("Digit assigned to most-frequent symbol:")
    for d, c in sorted(digit_of_most_freq.items()):
        print(f"  digit {d}: {c}")
    print()
    print("Digit assigned to least-frequent symbol:")
    for d, c in sorted(digit_of_least_freq.items()):
        print(f"  digit {d}: {c}")
    print()
    print("Digit assigned to first-seen symbol:")
    for d, c in sorted(digit_of_first_seen.items()):
        print(f"  digit {d}: {c}")
    print()
    print("Digit assigned to last-seen symbol:")
    for d, c in sorted(digit_of_last_seen.items()):
        print(f"  digit {d}: {c}")

    print()
    print("Lex-match counts distribution (how many first-seen symbols get digit i in gold bijection):")
    cnt = Counter(lex_match_counts)
    for k in sorted(cnt.keys()):
        print(f"  match count {k}: {cnt[k]}")

    print()
    print("ASCII-match counts distribution:")
    cnt = Counter(ascii_match_counts)
    for k in sorted(cnt.keys()):
        print(f"  match count {k}: {cnt[k]}")

    # ---- Per-puzzle bijection count ----
    print()
    print("Per-puzzle: count of gold-matching bijections")
    bij_count = Counter()
    for row in rows_with_hits:
        bij_count[row["n_hits"]] += 1
    for k in sorted(bij_count.keys()):
        print(f"  {k} hits: {bij_count[k]} puzzles")

    # ---- Repeat focused analysis: ONLY puzzles with a UNIQUE gold-matching bijection ----
    print()
    print("=" * 70)
    print("FOCUSED ANALYSIS: only puzzles with EXACTLY ONE gold-matching bijection")
    print("=" * 70)
    unique_rows = [r for r in rows_with_hits if r.get("n_hits", 0) == 1]
    print(f"\n{len(unique_rows)} puzzles have a UNIQUE gold-matching bijection")

    if unique_rows:
        u_digit_of_first_seen = Counter()
        u_digit_of_last_seen = Counter()
        u_digit_of_most_freq = Counter()
        u_lex_match_counts = []
        u_ascii_match_counts = []
        for row in unique_rows:
            hit = row["all_hits"][0]
            mapping = hit["mapping"]
            feats = analyze_bijection_features(mapping, row["first_seen"], row["symbol_freq"])
            u_digit_of_first_seen[feats["digit_of_first_seen"]] += 1
            u_digit_of_last_seen[feats["digit_of_last_seen"]] += 1
            u_digit_of_most_freq[feats["digit_of_most_freq"]] += 1
            u_lex_match_counts.append(feats["lex_match_count"])
            u_ascii_match_counts.append(feats["ascii_match_count"])

        print()
        print("Digit assigned to first-seen symbol (uniqueness-filtered):")
        for d, c in sorted(u_digit_of_first_seen.items()):
            print(f"  digit {d}: {c}")
        print()
        print("Digit assigned to last-seen symbol (uniqueness-filtered):")
        for d, c in sorted(u_digit_of_last_seen.items()):
            print(f"  digit {d}: {c}")
        print()
        print("Digit assigned to most-frequent symbol (uniqueness-filtered):")
        for d, c in sorted(u_digit_of_most_freq.items()):
            print(f"  digit {d}: {c}")

        print()
        print("Lex match counts (uniqueness-filtered):")
        cnt = Counter(u_lex_match_counts)
        for k in sorted(cnt.keys()):
            print(f"  match {k}: {cnt[k]}")

        # Heuristic hits
        print()
        print("Heuristic hit rate on unique-bijection puzzles:")
        for row in unique_rows:
            heuristics = all_heuristics(row)
            hits = row["all_hits"]
            for hname, predicted in heuristics.items():
                matched, _ = matches_any_hit(predicted, hits)
                if matched:
                    print(f"  PERFECT: heuristic={hname}, puzzle={row['id']}")


if __name__ == "__main__":
    main()
