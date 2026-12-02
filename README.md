# prime-engine

**Primegram Defender** is a small defensive (Purple Team) model that audits **your own code**. Give it code from your app and it replies with:

```
Vulnerability: [what is wrong]. Risk: [what could happen]. Fix: [exact secure code or steps].
```

It always gives a fix. It is trained only on examples of auditing the Primegram X app in a local lab.

> ⚠️ **For authorized testing only.** Use it only on code and systems you own or have written permission to test. The model is not meant to produce attack instructions against real websites, services, or accounts, and you must not use it that way.

## What's in the repo

| File | Purpose |
|---|---|
| `dataset/security-dataset.jsonl` | 100 instruction/input/output examples (10 per topic) |
| `train.py` | Unsloth LoRA fine-tune of Qwen2.5-1.5B-Instruct (4-bit), ready for Colab |
| `.gitignore` | Keeps `output/`, `.env` and `__pycache__/` out of git |

Topics covered: weak login / no rate limiting, SQL injection, XSS in chat/DMs, weak password reset, plain-text passwords, missing 2FA, IDOR, exposed API keys, missing input validation, and session hijacking.

## Train in Google Colab

1. Open a new notebook at <https://colab.research.google.com>.
2. **Runtime → Change runtime type → T4 GPU**.
3. Add your Hugging Face token: click the 🔑 **Secrets** icon in the left sidebar, add `HF_TOKEN` (a token with *write* access), and turn on notebook access.
4. Run:

```python
!git clone https://github.com/omerijavan-sys/prime-engine
%cd prime-engine
!python train.py
```

The script installs Unsloth, loads `Qwen2.5-1.5B-Instruct` in 4-bit, and trains LoRA adapters (r=16, alpha=16) for 100 steps with batch size 2. It then saves to `./output`, pushes to `javan009/primegram-defender-v1`, and prints `Training complete`. On a T4 this takes about 5–10 minutes.

If `HF_TOKEN` isn't set, training still runs and saves to `./output`, but the upload is skipped.

## Use the model

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    "javan009/primegram-defender-v1", max_seq_length=2048, load_in_4bit=True)
FastLanguageModel.for_inference(model)

code = """app.get('/api/messages/:id', async (req, res) => {
  res.json(await Message.findById(req.params.id));
});"""

messages = [
    {"role": "system", "content": "You are Primegram Defender, a defensive Purple Team assistant that audits the user's own code in an authorized lab. Always answer 'Vulnerability: ... Risk: ... Fix: ...' with a concrete secure fix."},
    {"role": "user", "content": "Audit this code from my own Primegram X app running in my local lab and give the fix.\n\n" + code},
]
ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
out = model.generate(input_ids=ids, max_new_tokens=300, temperature=0.2, do_sample=True)
print(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

## Limitations

- 100 examples and 100 steps make a small demo model. It can miss issues or suggest incomplete fixes, so always review its output and test the fixes yourself.
- It does not replace a proper security review, SAST/DAST tools, or a professional pentest.

## Extending the dataset

Add lines to `dataset/security-dataset.jsonl` in the same format:

```json
{"instruction": "Audit this code from my own Primegram X app ...", "input": "<code>", "output": "Vulnerability: ... Risk: ... Fix: ..."}
```
