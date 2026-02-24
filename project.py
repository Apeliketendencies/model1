# qlora_tinyllama.py
# Minimal QLoRA fine-tuning script for TinyLlama

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

# 1. Load model + tokenizer (TinyLlama base)
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    #load_in_4bit=True,          # quantize to 4-bit
    device_map="auto",          # automatically place layers on GPU(s)
)

# 2. Attach LoRA adapters
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj","v_proj"],  # attention layers
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# 3. Load a dataset (replace with your own file if desired)
# Example: wikitext for unsupervised fine-tuning
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 4. Training arguments
training_args = TrainingArguments(
    output_dir="./qlora-tinyllama-results",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=50,
    save_steps=500,
    fp16=True,
)

# 5. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
)

# 6. Train
trainer.train()

# 7. Save fine-tuned model
model.save_pretrained("tinyllama-qlora-finetuned")
tokenizer.save_pretrained("tinyllama-qlora-finetuned")
