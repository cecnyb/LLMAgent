

import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

import warnings
warnings.filterwarnings("ignore")      

print("CUDA available:", torch.cuda.is_available())

model_dir = 'models/bitnet'
device = "cuda" if torch.cuda.is_available() else "cpu"

bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
act_dtype = torch.bfloat16 if bf16_ok else torch.float32
torch.set_default_dtype(torch.float32)

tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)

model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=act_dtype,
    low_cpu_mem_usage=True,
    device_map="auto",
    local_files_only=True,
)
# ---- Tiny KB
FAQ = [
    {"id":"p1","q":"What is your return policy?","a":"You can return within 30 days in original condition."},
    {"id":"p2","q":"Do you ship internationally?","a":"Yes, we ship to most countries via EMS/DHL."},
    {"id":"p3","q":"Are products safe for sensitive skin?","a":"Patch test first; most items are dermatologically tested."},
]

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu")
KB_TEXTS = [f"{x['q']} {x['a']}" for x in FAQ]
E = np.vstack([embedder.encode(t, convert_to_numpy=True) for t in KB_TEXTS])

def search(query, k=3):
    qv = embedder.encode(query, convert_to_numpy=True)
    sims = (E @ qv) / (np.linalg.norm(E, axis=1) * (np.linalg.norm(qv) + 1e-8))
    idx = np.argsort(-sims)[:k]
    return [FAQ[i] | {"score": float(sims[i])} for i in idx]

SYS = """You are a helpful K-beauty customer support agent. Answer user questions using ONLY the provided Context.
If the user’s question asks about a situation not covered in Context, 
say clearly what is missing but try to reason about an appropriate answer."""


@torch.inference_mode()
def generate_answer(user_text, passages):
    context = "\n".join(
        f"[{p['id']}] Q: {p['q']}\nA: {p['a']}" for p in passages
    ) if passages else "(no context)"


    messages = [
        {"role": "system", "content": SYS},
        {"role": "user",   "content": f"Context:\n{context}\n\nUser: {user_text}\nAnswer:"},
    ]
    # 1) render chat -> text
    rendered = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,   
        tokenize=False                # return a string, not tensors
    )

    # 2) tokenize to get a dict (mapping) with attention_mask
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    enc = tok(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}  # dict with input_ids & attention_mask

    # 3) generate (choose greedy OR sampling)
    out = model.generate(
        **enc,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )

    # 4) slice just the newly generated tokens
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def gen_answer(question, passages):
    prompt = f"Question: {question}\nAnswer:"
    inputs = tok(prompt, return_tensors="pt").to(device)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    with torch.no_grad():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tok.eos_token_id,
            pad_token_id=pad_id,
            use_cache=True
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        answer_ids = gen_ids[0, inputs.input_ids.shape[1]:]
        return tok.decode(answer_ids, skip_special_tokens=True).strip()

if __name__ == "__main__":
    print("Open-model RAG (GPU). Type 'exit' to quit.")
    while True:
        q = input("> ").strip()
        if q.lower() in {"exit","quit"}: break
        ctx = search(q, k=3)
        print("\nAgent:", generate_answer(q, ctx), "\n")
