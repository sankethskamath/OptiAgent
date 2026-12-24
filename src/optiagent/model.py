import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optiagent.agent import TOOLS


def load_model(name, max_new_tokens=400):
    """Load a chat model and return a function: model(messages) gives the reply as text."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    network = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    if torch.cuda.is_available():
        network = network.to("cuda")

    def model(messages):
        text = tokenizer.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to(network.device)
        output = network.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.8, top_k=20
        )
        prompt_length = inputs["input_ids"].shape[1]
        return tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True).strip()

    return model
