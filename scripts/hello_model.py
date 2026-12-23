import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optiagent.benchmark import load

NAME = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16)

request = load("dev")[4]["request"]
messages = [{"role": "user", "content": request + "\n\nList the rules in this request."}]

# 1. Add the chat markers
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
print(text)

# 2. Turn the text into token IDs
inputs = tokenizer(text, return_tensors="pt")
print(inputs["input_ids"])

# 3. Generate
output = model.generate(
    **inputs, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.8, top_k=20
)

# 4. Your turn: print only the model's reply
prompt_length = inputs["input_ids"].shape[1]
model_response = tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True)
print(model_response)