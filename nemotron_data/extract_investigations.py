"""Extract predicted answers from investigation files for unverified problems."""
import json, os, re
from pathlib import Path

COMBINED = Path("final_combined_predictions.jsonl")
FAILED = Path("failed_predictions.jsonl")
INV_DIR = Path("/home/kd/Desktop/proj/kaggle/nemotron/dataset/huikang-upstream/investigations")

final = {d["id"]: d for d in [json.loads(l) for l in COMBINED.open()]}
failed = {d["id"]: d for d in [json.loads(l) for l in FAILED.open()]}

# Find all unverified problems with investigation files
unverified_with_inv = []
for pid, d in final.items():
    inv_path = INV_DIR / f"{pid}.txt"
    if not d.get("verified") and inv_path.exists():
        unverified_with_inv.append(pid)

print(f"Unverified problems with investigation files: {len(unverified_with_inv)}")

new_verified = []
for pid in unverified_with_inv:
    content = (INV_DIR / f"{pid}.txt").read_text()
    gold = str(failed.get(pid, {}).get("answer", "")).strip()

    # Try multiple patterns to extract predicted answer
    patterns = [
        r"predicted answer[:\-\s]+`?([^\n`]+)`?",
        r"answer[:\s]+`([^`]+)`",
        r"output[:\s]+`([^`]+)`",
        r"result[:\s]+`([^`]+)`",
    ]
    pred = None
    for pat in patterns:
        m = re.search(pat, content, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip().strip("`'\"")
            # Remove confidence notes or parenthetical
            candidate = re.sub(r"\s*\(.*\)", "", candidate).strip()
            if candidate:
                pred = candidate
                break

    if pred is not None:
        if pred == gold:
            new_verified.append((pid, pred))
            print(f"  MATCH   {pid}: pred={repr(pred)}")
        else:
            print(f"  WRONG   {pid}: pred={repr(pred)} gold={repr(gold)}")
    else:
        print(f"  NO_PRED {pid}: gold={repr(gold)}")

print(f"\nNew verified from investigation files: {len(new_verified)}")

if new_verified:
    # Update combined file
    n_updated = 0
    for pid, pred in new_verified:
        if pid in final and not final[pid].get("verified"):
            final[pid]["prediction"] = pred
            final[pid]["verified"] = True
            final[pid]["source"] = "investigation_file"
            n_updated += 1

    with COMBINED.open("w") as f:
        for d in final.values():
            f.write(json.dumps(d) + "\n")

    total = len(final)
    verified = sum(1 for d in final.values() if d.get("verified"))
    print(f"Updated {n_updated} entries. Total: {verified}/{total} = {verified/total:.1%}")
