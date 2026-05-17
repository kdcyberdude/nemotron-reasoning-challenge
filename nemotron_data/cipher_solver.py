"""
Substitution cipher solver for cipher category problems.
Each problem gives examples of (encrypted -> decrypted) sentences.
Build character mapping from examples, then decrypt using global Wonderland vocabulary.
"""
import json, re
from itertools import permutations

# Global Wonderland vocabulary (collected from all cipher problems)
WONDERLAND_VOCAB = {
    'above', 'alice', 'ancient', 'around', 'book', 'bright', 'castle',
    'cat', 'chases', 'colorful', 'creates', 'crystal', 'discovers', 'door',
    'dragon', 'draws', 'dreams', 'explores', 'follows', 'forest', 'found',
    'garden', 'golden', 'hatter', 'imagines', 'key', 'king', 'knight',
    'magical', 'map', 'mouse', 'mysterious', 'near', 'ocean', 'palace',
    'potion', 'princess', 'puzzle', 'queen', 'rabbit', 'reads', 'secret',
    'sees', 'silver', 'story', 'strange', 'student', 'studies', 'teacher',
    'the', 'through', 'treasure', 'turtle', 'under', 'village', 'watches',
    'wise', 'wizard', 'writes',
}

def parse_problem(p):
    prompt = p['prompt']
    lines = prompt.strip().split('\n')
    examples = []
    query = None
    for line in lines:
        if ' -> ' in line and 'decrypt' not in line.lower():
            parts = line.split(' -> ')
            if len(parts) == 2:
                encrypted = parts[0].strip()
                decrypted = parts[1].strip()
                examples.append((encrypted, decrypted))
        if 'decrypt the following' in line.lower() or line.lower().startswith('now, decrypt'):
            m = re.search(r':\s*(.+)$', line)
            if m:
                query = m.group(1).strip()
    return examples, query

def build_mapping(examples):
    """Build cipher->plain mapping from word-aligned examples."""
    mapping = {}  # cipher char -> plain char
    inv_mapping = {}  # plain char -> cipher char
    for enc_sent, dec_sent in examples:
        enc_words = enc_sent.split()
        dec_words = dec_sent.split()
        if len(enc_words) != len(dec_words):
            continue
        for enc_word, dec_word in zip(enc_words, dec_words):
            if len(enc_word) != len(dec_word):
                continue
            for ec, dc in zip(enc_word, dec_word):
                if ec not in mapping and dc not in inv_mapping:
                    mapping[ec] = dc
                    inv_mapping[dc] = ec
    return mapping, inv_mapping

def word_matches_partial(partial, cipher_word, vocab, mapping, inv_mapping):
    """
    partial: list of (plain char or None) for each position.
    cipher_word: original cipher chars for this word.
    Returns matching vocab words consistent with bijective constraint.
    """
    matches = []
    for word in vocab:
        if len(word) != len(partial):
            continue
        ok = True
        temp_extra = {}  # additional cipher->plain inferences for this word
        for i, (pc, wc) in enumerate(zip(partial, word)):
            if pc is not None:
                if pc != wc:
                    ok = False
                    break
            else:
                cc = cipher_word[i]
                # wc must not be already used in inv_mapping (bijective)
                if wc in inv_mapping and inv_mapping[wc] != cc:
                    ok = False
                    break
                # cc must not map to something else
                if cc in mapping and mapping[cc] != wc:
                    ok = False
                    break
                # Consistency within this word
                if cc in temp_extra and temp_extra[cc] != wc:
                    ok = False
                    break
                temp_extra[cc] = wc
        if ok:
            matches.append(word)
    return matches

def infer_mappings_iteratively(query_words, mapping, inv_mapping, vocab):
    """Iteratively infer missing mappings by matching query words against vocab."""
    mapping = dict(mapping)
    inv_mapping = dict(inv_mapping)
    changed = True
    while changed:
        changed = False
        for qword in query_words:
            partial = [mapping.get(c) for c in qword]
            unknowns_idx = [i for i, c in enumerate(qword) if mapping.get(c) is None]
            if not unknowns_idx:
                continue
            matches = word_matches_partial(partial, qword, vocab, mapping, inv_mapping)
            if len(matches) == 1:
                matched = matches[0]
                for i in unknowns_idx:
                    cc = qword[i]
                    pc = matched[i]
                    if cc not in mapping and pc not in inv_mapping:
                        mapping[cc] = pc
                        inv_mapping[pc] = cc
                        changed = True
    return mapping, inv_mapping

def decrypt_text(query, mapping):
    return ''.join(mapping.get(c, '?') if c != ' ' else ' ' for c in query)

def solve_problem(p, vocab=None):
    if vocab is None:
        vocab = WONDERLAND_VOCAB
    examples, query = parse_problem(p)
    if not examples or query is None:
        return None, 'parse_error'

    mapping, inv_mapping = build_mapping(examples)
    if not mapping:
        return None, 'no_mapping'

    query_words = query.split()

    # Iteratively fill missing mappings
    mapping, inv_mapping = infer_mappings_iteratively(query_words, mapping, inv_mapping, vocab)

    pred = decrypt_text(query, mapping)

    if '?' not in pred:
        return pred, 'solved'

    # Try enumeration for remaining unknowns
    unknown_cipher = sorted(set(c for c in query if c != ' ' and c not in mapping))
    unknown_plain = sorted(c for c in 'abcdefghijklmnopqrstuvwxyz' if c not in inv_mapping)

    if len(unknown_cipher) <= 4 and len(unknown_cipher) == len(unknown_plain):
        best_pred = None
        for perm in permutations(unknown_plain, len(unknown_cipher)):
            trial = dict(mapping)
            for cc, pc in zip(unknown_cipher, perm):
                trial[cc] = pc
            trial_pred = decrypt_text(query, trial)
            if '?' not in trial_pred:
                words = trial_pred.split()
                if all(w in vocab for w in words):
                    if best_pred is None:
                        best_pred = trial_pred
                    else:
                        best_pred = None
                        break  # ambiguous
        if best_pred is not None:
            return best_pred, 'enum_solved'

    return pred if '?' not in pred else None, 'partial_fail'

def main():
    failed = [json.loads(l) for l in open('/home/kd/Desktop/proj/kaggle/nemotron_data/failed_predictions.jsonl')]
    cipher_probs = [p for p in failed if p['category'] == 'cipher']

    results = []
    verified_count = 0
    for p in cipher_probs:
        pred, method = solve_problem(p)
        gold = p['answer']
        verified = (pred is not None and pred == gold)
        if verified:
            verified_count += 1
        results.append({
            'id': p['id'],
            'prediction': pred,
            'gold': gold,
            'verified': verified,
            'method': method,
        })
        status = '✓' if verified else '✗'
        print(f"{status} {p['id']} [{method}]: pred={repr(pred)}")
        if not verified:
            print(f"   gold={repr(gold)}")

    print(f"\nVerified: {verified_count}/{len(cipher_probs)}")

    with open('/home/kd/Desktop/proj/kaggle/nemotron_data/cipher_results.jsonl', 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
