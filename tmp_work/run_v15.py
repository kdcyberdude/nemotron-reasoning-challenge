"""Run v15 solver on 30e4b199."""
import json
import sys
sys.path.insert(0, '/home/kd/Desktop/proj/kaggle/nemotron/nemotron_data/crypto_solver')

from solver_v15 import solve_one

with open('/home/kd/Desktop/proj/kaggle/nemotron/dataset/problems/30e4b199.jsonl') as f:
    problem = json.loads(f.readline())

print(f"Problem: {problem['question']} -> {problem['answer']}")
print(f"Examples:")
for e in problem['examples']:
    print(f"  {e['input_value']} -> {e['output_value']}")

result = solve_one(problem, budget=300)
print(f"\nResult: {json.dumps(result, indent=2, default=str)}")
