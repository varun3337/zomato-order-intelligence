"""One local CPU model shared by the four language tasks."""
from functools import lru_cache
from pathlib import Path

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SEED = 42


def prompt(name):
    return Path(f"prompts/{name}.txt").read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def load_qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN, dtype=torch.float32, use_safetensors=True
    ).to("cpu").eval()
    return tokenizer, model


def generate(instruction, limit):
    import torch
    tokenizer, model = load_qwen()
    messages = [{"role": "user", "content": instruction}]
    batch = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True
    )
    with torch.inference_mode():
        output = model.generate(
            **batch, max_new_tokens=limit, do_sample=False, num_beams=1,
            pad_token_id=tokenizer.eos_token_id
        )
    # Never parse the prompt's worked examples as model output.
    new_tokens = output[0, batch["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
