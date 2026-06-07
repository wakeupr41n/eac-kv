import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import random
import numpy as np

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    "state-spaces/mamba-130m-hf", torch_dtype=torch.float16, device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
tokenizer.pad_token = tokenizer.eos_token
model.eval()

def get_answer_logprob(prompt):
    lp_yes = 0
    lp_no = 0
    for answer in ["Yes", "No"]:
        full = prompt + answer
        inputs = tokenizer(full, return_tensors="pt").to(model.device)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        plen = prompt_ids.shape[1]
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        completion_ids = inputs.input_ids[0, plen:]
        lp = 0
        for i, tid in enumerate(completion_ids):
            pos = plen + i - 1
            lp += torch.log_softmax(logits[0, pos, :], dim=-1)[tid].item()
        if answer == "Yes":
            lp_yes = lp
        else:
            lp_no = lp
    return "Yes" if lp_yes > lp_no else "No"

def generate_answer(prompt, max_new=10):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            temperature=1.0,
        )
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
    return response.strip()

# ===== sorted? evaluation =====
def eval_sorted_logprob(n=400, seq_len=8):
    correct = 0
    for i in range(n):
        numbers = [random.randint(0, 100) for _ in range(seq_len)]
        if random.random() < 0.5:
            numbers.sort()
            answer = "Yes"
        else:
            while numbers == sorted(numbers):
                random.shuffle(numbers)
            answer = "No"
        nums_str = ", ".join(str(x) for x in numbers)
        prompt = "List: [" + nums_str + "]\nIs this list sorted in ascending order? "
        pred = get_answer_logprob(prompt)
        if pred == answer:
            correct += 1
        if (i + 1) % 100 == 0:
            print("  sorted? logprob: %d/%d, acc=%.1f%%" % (i + 1, n, correct / (i + 1) * 100))
    return correct / n * 100

def eval_sorted_gen(n=400, seq_len=8):
    correct = 0
    for i in range(n):
        numbers = [random.randint(0, 100) for _ in range(seq_len)]
        if random.random() < 0.5:
            numbers.sort()
            answer = "Yes"
        else:
            while numbers == sorted(numbers):
                random.shuffle(numbers)
            answer = "No"
        nums_str = ", ".join(str(x) for x in numbers)
        prompt = "List: [" + nums_str + "]\nIs this list sorted in ascending order? Answer:"
        resp = generate_answer(prompt)
        if answer.lower() in resp.lower():
            correct += 1
        if (i + 1) % 100 == 0:
            print("  sorted? gen: %d/%d, acc=%.1f%%" % (i + 1, n, correct / (i + 1) * 100))
    return correct / n * 100

# ===== sum>threshold evaluation =====
def eval_sum_threshold_logprob(n=400, seq_len=8):
    correct = 0
    for i in range(n):
        numbers = [random.randint(-50, 50) for _ in range(seq_len)]
        total = sum(numbers)
        if random.random() < 0.5:
            answer = "Yes"
            lo = min(-300, total - 1)
            hi = total - 1
            if hi < lo:
                hi = lo
            threshold = random.randint(lo, hi)
        else:
            answer = "No"
            lo = total
            hi = 300
            if hi < lo:
                hi = lo
            threshold = random.randint(lo, hi)
        nums_str = ", ".join(str(x) for x in numbers)
        prompt = "List: [" + nums_str + "]\nSum=" + str(total) + ". Is sum > " + str(threshold) + "? "
        pred = get_answer_logprob(prompt)
        if pred == answer:
            correct += 1
        if (i + 1) % 100 == 0:
            print("  sum>threshold logprob: %d/%d, acc=%.1f%%" % (i + 1, n, correct / (i + 1) * 100))
    return correct / n * 100

def eval_sum_threshold_gen(n=400, seq_len=8):
    correct = 0
    for i in range(n):
        numbers = [random.randint(-50, 50) for _ in range(seq_len)]
        total = sum(numbers)
        if random.random() < 0.5:
            answer = "Yes"
            lo = min(-300, total - 1)
            hi = total - 1
            if hi < lo:
                hi = lo
            threshold = random.randint(lo, hi)
        else:
            answer = "No"
            lo = total
            hi = 300
            if hi < lo:
                hi = lo
            threshold = random.randint(lo, hi)
        nums_str = ", ".join(str(x) for x in numbers)
        prompt = "List: [" + nums_str + "]\nSum=" + str(total) + ". Is sum > " + str(threshold) + "? Answer:"
        resp = generate_answer(prompt)
        if answer.lower() in resp.lower():
            correct += 1
        if (i + 1) % 100 == 0:
            print("  sum>threshold gen: %d/%d, acc=%.1f%%" % (i + 1, n, correct / (i + 1) * 100))
    return correct / n * 100

print("\n============ EVALUATION: Mamba-130M ============\n")

s1 = eval_sorted_logprob(400)
s2 = eval_sorted_gen(400)

st1 = eval_sum_threshold_logprob(400)
st2 = eval_sum_threshold_gen(400)

print("\n============ FINAL RESULTS ============\n")
print("%-28s %-14s %-14s %-14s" % ("Task", "Mamba-130M", "MPLR-RingBPC", "Phi-2"))
print("%-28s %-14s %-14s %-14s" % ("sorted? (logprob)", "%.1f%%" % s1, "96.9%", "53.5%"))
print("%-28s %-14s %-14s %-14s" % ("sorted? (generation)", "%.1f%%" % s2, "96.9%", "53.5%"))
print("%-28s %-14s" % ("sum>threshold (logprob)", "%.1f%%" % st1))
print("%-28s %-14s" % ("sum>threshold (generation)", "%.1f%%" % st2))

torch.cuda.empty_cache()
