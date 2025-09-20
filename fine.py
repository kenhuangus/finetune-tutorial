import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import torch
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

print("Step 1: Setting up environment")
print(f"Python version: {sys.version}")
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()} (Expected: False, running on CPU)")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU

print("Step 2: Creating small demo cybersecurity dataset (public from simulated sources)")
# For demo purposes, using sample cybersecurity texts from public sources
cyber_texts = [
    "Phishing is a cyber attack where attackers disguise themselves as trustworthy entities to obtain sensitive information like passwords.",
    "Malware refers to malicious software designed to harm computers or steal data, including viruses, worms, and trojans.",
    "A firewall is a network security device that monitors and controls incoming and outgoing network traffic based on security rules.",
    "Encryption is the process of converting data into a ciphertext to prevent unauthorized access, crucial for data protection in cybersecurity.",
    "Cybersecurity threats include phishing, malware, ransomware, and DDoS attacks, requiring robust defense strategies.",
    "Multi-factor authentication adds an extra layer of security by requiring multiple verification methods for access.",
    "Zero-day exploits are vulnerabilities in software that are unknown to the vendor, making them particularly dangerous.",
    "Ransomware encrypts victim data and demands payment for decryption, often spreading via email attachments.",
    "SQL injection is a code injection technique that attacks data-driven applications by inserting malicious SQL queries.",
    "Endpoint protection tools help secure devices connected to a network from cyber threats.",
    "Cryptocurrency scam involves fraudulent schemes targeting digital currencies, like fake ICOs or wallet theft.",
    "Denial-of-service attacks aim to make online services unavailable by overwhelming them with traffic.",
    "Social engineering manipulates people into divulging confidential information through psychological tricks."
]
from datasets import Dataset
dataset = Dataset.from_dict({"text": cyber_texts})
# Split into train, validation, test for proper fine-tuning evaluation
train_val = dataset.train_test_split(test_size=0.4, seed=42)
train_data = train_val['train']
val_test = train_val['test'].train_test_split(test_size=0.5, seed=42)
val_data = val_test['train']
test_data = val_test['test']

print(f"Dataset split: Train {len(train_data)}, Val {len(val_data)}, Test {len(test_data)} examples")
print(f"Train Sample: {train_data[0]}")

print("Step 3: Preprocessing data")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b-it")
tokenizer.pad_token = tokenizer.eos_token  # Set PAD to EOS for Gemma
model_name = "google/gemma-2b-it"
max_length = 512

def preprocess_function(examples):
    texts = examples["text"]
    inputs = tokenizer(texts, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    inputs["labels"] = inputs["input_ids"].clone()
    return inputs

train_dataset = train_data.map(preprocess_function, batched=True)
val_dataset = val_data.map(preprocess_function, batched=True)
test_dataset = test_data.map(preprocess_function, batched=True)
print("Data preprocessed for causal LM fine-tuning")

print("Step 4: Loading Gemma-2b model on CPU")
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu", torch_dtype=torch.float32)
print(f"Model loaded. Parameter count: {model.num_parameters()}")

# LoRA config for efficient fine-tuning on CPU
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("Step 5: Defining evaluation prompts for cybersecurity knowledge")
eval_prompts = [
    "Explain what phishing is and how to avoid it.",
    "What are the main types of malware?",
    "How does a firewall protect a network?",
    "What is encryption and why is it important in cybersecurity?"
]

def evaluate_model(model, prompts, name):
    print(f"\n---{name} Evaluation---")
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Prompt: {prompt}\nResponse: {response}\n")

print("Step 6: Before fine-tuning - Base model evaluation")
evaluate_model(model, eval_prompts, "Base Model")

print("Step 7: Fine-tuning the model")
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1,  # Small batch for CPU
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=2,  # Increased for lower loss
    learning_rate=2e-4,
    save_steps=500,
    logging_steps=10,
    eval_strategy="epoch",  # Eval per epoch to monitor val loss
    save_total_limit=2,
    bf16=False,  # No bfloat16 on CPU
    fp16=False,  # Using float32
    dataloader_num_workers=0  # Avoid multiprocess issues
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,  # Validation for monitoring
    tokenizer=tokenizer
)

print("Training started...")
trainer.train()
print("Fine-tuning completed.")

# Evaluate on validation and test sets for loss metrics
print("Step 8a: Evaluating fine-tuned model on validation set")
val_results = trainer.evaluate(val_dataset)
val_loss = val_results["eval_loss"]
print(f"Validation Loss: {val_loss}")

print("Step 8b: Evaluating fine-tuned model on test set")
test_results = trainer.evaluate(test_dataset)
test_loss = test_results["eval_loss"]
print(f"Test Loss: {test_loss}")

print("Step 8c: Prompt-based evaluation after fine-tuning")
evaluate_model(model, eval_prompts, "Fine-tuned Model")

print("Step 9: Saving the fine-tuned model")
model.save_pretrained("./finetuned_gemma_cyber")
print("Model saved. Fine-tuning pipeline complete.")
