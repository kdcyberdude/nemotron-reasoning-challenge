#!/usr/bin/env python3
"""Diagnostic: can D6 adapter solve synth_v3 training puzzles (in-distribution)?

Uses the same Unsloth loading path as the training script to avoid the
PeftModel.from_pretrained / NemotronH incompatibility.
"""
import json
import os
import re
import sys
import torch

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

BASE = '/home/kd/Desktop/proj/kaggle/nemotron'
ADAPTER = f'{BASE}/cryptarithm_guess_plan/runs/exp-d6-s5-v3-800tok/adapter_step300'
DATA = f'{BASE}/cryptarithm_guess_plan/data/synth_v3.jsonl'
N = 30

sys.path.insert(0, BASE)


def extract_boxed(text):
    for pattern in [r'\\boxed\{([^}]*)\}', r'\\\\boxed\{([^}]*)\}']:
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    return None


def main():
    print('Loading model via Unsloth...', flush=True)
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ADAPTER,
        max_seq_length=8192,
        load_in_4bit=False,
        load_in_8bit=False,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation='eager',
    )
    FastLanguageModel.for_inference(model)
    print('Model loaded. Running inference on synth_v3...', flush=True)

    puzzles = []
    with open(DATA) as f:
        for i, line in enumerate(f):
            if i >= N:
                break
            puzzles.append(json.loads(line))

    correct = 0
    for i, puz in enumerate(puzzles):
        prompt = puz['prompt']
        gold = puz['answer']
        inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = model.generate(
                inputs['input_ids'],
                max_new_tokens=800,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        pred = extract_boxed(gen)
        match = pred is not None and pred.strip() == gold.strip()
        if match:
            correct += 1
        status = 'CORRECT' if match else 'WRONG'
        gen_snippet = gen[:80].replace('\n', ' ')
        print(f'[{i+1:02d}] gold={gold!r:12s} pred={pred!r:12s} {status}', flush=True)
        if i < 3:
            print(f'       gen: {gen_snippet}', flush=True)

    print(f'\nIn-distribution result: {correct}/{N} = {correct/N*100:.1f}%', flush=True)


if __name__ == '__main__':
    main()
