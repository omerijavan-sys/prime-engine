"""
prime-engine: fine-tune a defensive Purple Team code-audit model with Unsloth.

Run in Google Colab (GPU runtime) with:
    !git clone https://github.com/omerijavan-sys/prime-engine
    %cd prime-engine
    !python train.py

Requires a Colab secret named HF_TOKEN (write access) to push to the Hub.
"""
import os
import subprocess
import sys

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
HUB_REPO = "javan009/primegram-defender-v1"
OUTPUT_DIR = "./output"
MAX_SEQ_LEN = 2048
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "dataset", "security-dataset.jsonl")
DATASET_URL = "https://raw.githubusercontent.com/omerijavan-sys/prime-engine/main/dataset/security-dataset.jsonl"

SYSTEM_PROMPT = (
    "You are Primegram Defender, a defensive Purple Team assistant that audits the user's own code "
    "in an authorized lab. For every issue, answer in the format "
    "'Vulnerability: ... Risk: ... Fix: ...' and always give a concrete secure fix. "
    "Never provide instructions for attacking real websites, systems, or accounts."
)


def install_deps():
    """Install Unsloth and dependencies if they are missing."""
    try:
        import unsloth  # noqa: F401
        import trl  # noqa: F401
        return
    except ImportError:
        pass
    print("Installing unsloth and dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "trl", "peft", "accelerate", "bitsandbytes", "datasets", "huggingface_hub"])


def get_hf_token():
    try:
        from google.colab import userdata  # only exists in Colab
        token = userdata.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")


def ensure_dataset():
    if os.path.exists(DATASET_PATH):
        return DATASET_PATH
    print(f"Dataset not found locally, downloading from {DATASET_URL}")
    import urllib.request
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
    return DATASET_PATH


def main():
    install_deps()

    # Unsloth must be imported before transformers/trl to apply its patches.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")

    # 1. Load base model in 4-bit
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    # 2. Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # 3. Load dataset and format with the Qwen chat template
    dataset = load_dataset("json", data_files=ensure_dataset(), split="train")

    def to_text(ex):
        user = ex["instruction"] + ("\n\n" + ex["input"] if ex["input"] else "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ex["output"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    dataset = dataset.map(to_text, remove_columns=dataset.column_names)
    print(f"Loaded {len(dataset)} training examples")

    # 4. Train
    cfg = dict(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=100,
        warmup_steps=5,
        learning_rate=2e-4,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        seed=3407,
        save_strategy="no",
        report_to="none",
    )
    try:  # older TRL
        args = SFTConfig(max_seq_length=MAX_SEQ_LEN, **cfg)
    except TypeError:  # newer TRL renamed it
        args = SFTConfig(max_length=MAX_SEQ_LEN, **cfg)

    try:
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, args=args)
    except TypeError:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=args)
    trainer.train()

    # 5. Save LoRA adapter locally
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved adapter to {OUTPUT_DIR}")

    # 6. Quick sanity check
    FastLanguageModel.for_inference(model)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Audit this code from my own Primegram X app:\n"
             "db.query(\"SELECT * FROM users WHERE id = \" + req.params.id)"}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=200, temperature=0.2, do_sample=True)
    print(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True))

    # 7. Push to Hugging Face
    token = get_hf_token()
    if token:
        model.push_to_hub(HUB_REPO, token=token)
        tokenizer.push_to_hub(HUB_REPO, token=token)
        print(f"Pushed to https://huggingface.co/{HUB_REPO}")
    else:
        print("HF_TOKEN not found in Colab secrets or environment; skipping Hub upload.")

    print("Training complete")


if __name__ == "__main__":
    main()
