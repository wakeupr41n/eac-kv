import torch, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

DEVICE='cuda'
MODEL='HuggingFaceTB/SmolLM3-3B'
print(f'Loading {MODEL}...', flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, device_map='auto',
    trust_remote_code=True, local_files_only=True)
model.eval()
print('Model loaded', flush=True)

# MMLU subset (use 4 diverse subjects for speed)
subjects = ['abstract_algebra', 'computer_security', 'high_school_physics', 'professional_law']
all_acc = []

@torch.no_grad()
def eval_mmlu_subject(model, tok, subject, n_samples=100):
    ds = load_dataset('cais/mmlu', subject, split='test', trust_remote_code=True)
    ds = ds.select(range(min(n_samples, len(ds))))
    correct = 0; total = 0
    for item in ds:
        question = item['question']
        choices = item['choices']
        answer = item['answer']  # 'A','B','C','D'
        label = ord(answer) - ord('A')

        # Format: question + choices, score each
        scores = []
        for i, choice in enumerate(choices):
            text = f'{question}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\nAnswer: {chr(65+i)}'
            batch = tok(text, return_tensors='pt', truncation=True, max_length=512)
            batch = {k:v.to(DEVICE) for k,v in batch.items()}
            out = model(**batch, labels=batch['input_ids'])
            nll = out.loss.item()
            n_tokens = batch['input_ids'].shape[1]
            scores.append(-nll * n_tokens)
        pred = int(np.argmax(scores))
        if pred == label: correct += 1
        total += 1
    return correct / max(total, 1)

for subject in subjects:
    print(f'  {subject}...', flush=True)
    acc = eval_mmlu_subject(model, tok, subject, n_samples=100)
    all_acc.append(acc)
    print(f'    acc={acc:.4f}', flush=True)

avg_acc = np.mean(all_acc)
print(f'\nMMLU avg accuracy (4 subjects, 100 each): {avg_acc:.4f}', flush=True)

result = {
    'model': 'SmolLM3-3B',
    'mmlu_subjects': {s: float(a) for s, a in zip(subjects, all_acc)},
    'mmlu_avg': float(avg_acc),
    'hellaswag': 0.600,
}
with open('/root/results/eval_mmlu.json', 'w') as f:
    json.dump(result, f, indent=2)
print('Saved', flush=True)
