import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    "state-spaces/mamba-130m-hf", torch_dtype=torch.float16, device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
tokenizer.pad_token = tokenizer.eos_token
model.eval()

# Test a few prompts
prompts = [
    "List: [3, 7, 15, 22, 45, 67, 89, 91]\nIs this list sorted in ascending order? Answer:",
    "The capital of France is",
    "1, 2, 3, 4, 5 - are these numbers sorted? Answer:",
]

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print("PROMPT:", prompt)
    print("GENERATED:", repr(generated))
    print("FULL:", repr(full[-100:]))
    print()

# Check tokenizer behavior
print("=== Tokenizer tests ===")
print("Yes token:", tokenizer.encode("Yes"))
print("No token:", tokenizer.encode("No"))
print(" yes token:", tokenizer.encode(" yes"))
print(" Yes token:", tokenizer.encode(" Yes"))
print()

# Check logprob for Yes vs No on sorted list
prompt = "List: [3, 7, 15, 22, 45, 67, 89, 91]\nIs this list sorted in ascending order? Answer:"
for answer in [" Yes", " No", "Yes", "No", " yes", " no"]:
    full_text = prompt + answer
    inputs = tokenizer(full_text, return_tensors="pt").to(model.device)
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
    print("Answer='%s': logprob=%.4f, tokens=%s" % (answer, lp, completion_ids.tolist()))

torch.cuda.empty_cache()
