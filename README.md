# Fine-Tuning Gemma:2B LLM on Cybersecurity Data (CPU Edition) - Educational Guide for Data Scientists

This project provides a hands-on, educational introduction to fine-tuning large language models (LLMs) for master's-level data science students. Using Google's Gemma-2B model and cybersecurity data (simulated public sources for demo), we demonstrate the full CPU-based fine-tuning pipeline with before-and-after evaluations to show domain adaptation. All code runs locally on CPU without CUDA, promoting understanding of resource-efficient AI.

## Table of Contents
- [Learning Objectives](#learning-objectives)
- [When to Fine-Tune vs. Use RAG](#when-to-fine-tune-vs-use-rag)
- [Parameter Optimization Techniques](#parameter-optimization-techniques)
- [Prerequisites](#prerequisites)
- [Setup Instructions](#setup-instructions)
- [Running the Pipeline](#running-the-pipeline)
- [Code Explanation (fine.py Breakdown)](#code-explanation-finepy-breakdown)
- [Results and Evaluation](#results-and-evaluation)
- [Contributing](#contributing)
- [License](#license)

## Learning Objectives
By the end of this guide, you'll understand:
- Data science practices in AI model customization.
- Fine-tuning LLMs for domain-specific tasks (e.g., cybersecurity knowledge enhancement).
- CPU constraints and efficiency optimizations.
- Ethical data sourcing and model deployment.

## When to Fine-Tune vs. Use RAG
Fine-tuning updates a model's parameters, while Retrieval-Augmented Generation (RAG) fetches external knowledge at inference without retraining. Choose based on your needs:

- **Fine-Tune When**:
  - You need the model to "internalize" domain-specific knowledge for direct, context-aware responses (e.g., specialized terminology in cybersecurity). Fine-tuning is ideal for generative tasks needing precise, ingrained expertise, like generating compliant code or security alerts. Use fine-tuning for long-term adaptations where model updates improve overall coherence.
  - Example: Fine-tuning Gemma on cybersecurity texts makes it generate more accurate explanations of threats without relying on external retrievals.

- **Use RAG When**:
  - Knowledge changes frequently (e.g., real-time news). RAG is better for factual recall where high accuracy from updated sources matters, avoiding costly retraining. It's efficient for cost-sensitive apps or when fine-tuning data is insufficient.
  - Example: For live cybersecurity reports, RAG pulls from a vector database of recent incidents instead of embedding them in the model.

In `fine.py`, we fine-tune because cybersecurity concepts (e.g., phishing, malware) benefit from model-level understanding, demonstrated by improved responses. For dynamic domains, combine fine-tuning + RAG.

## Parameter Optimization Techniques
Efficient fine-tuning reduces computational overhead, especially on CPU/GPU-limited setups:

- **Quantization**:
  - Reduces model precision (e.g., 16-bit float to 8-bit, 4-bit). Uses less memory/VRAM.
  - Example: FP4 quantization cuts resource use. In our codebase (see `fine.py` Step 4 comments), LoRA uses full precision for simplicity, but add `--load_in_4bit` for BitsAndBytes quantization if GPU available.
  - Trade-off: Slight accuracy loss for speed. Suitable for CPU? Yes, but full precision is fine for small models.

- **LoRA (Low-Rank Adaptation)**:
  - Trains only low-rank matrices added to original weights, not the whole model. Drastically reduces trainable parameters (here ~921K from 2.5M).
  - Example: In `fine.py`, `LoraConfig` sets rank r=8, keeping updates efficient. Ideal for CPU fine-tuning of large models.
  - For Example: If the original weight matrix is 1024×1024 (**1M** parameters), using r=8 means:

A: 1024×8 = 8,192 parameters
B: 8×1024 = 8,192 parameters
Total: ~**16K** parameters instead of **1M** (98%+ reduction!)

- **Other Techniques**:
  - Gradient Accumulation: Simulates larger batches on limited RAM (see `gradient_accumulation_steps=4` in `fine.py`).
  - Mixed Precision: Use FP16/BF16 if supported, but skipped for CPU compatibility.

Our code emphasizes LoRA for practicality, ensuring fine-tuning runs on standard hardware.

## Prerequisites
- Python 3.13+ (tested on 3.13.1)
- Libraries: torch, transformers, datasets, accelerate, peft, huggingface_hub
- No CUDA/GPU needed (pipeline runs on CPU)
- ~8-16GB RAM recommended for smooth execution

## Setup Instructions

### Windows
1. Clone/download project: `git clone <repo>` or unzip.
2. Create venv: `python -m venv finetune_env`
3. Activate: `finetune_env\Scripts\activate`
4. Install: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu` (CPU Torch), then `pip install transformers datasets accelerate peft huggingface_hub`

### Mac
1. Clone/download project.
2. Create venv: `python3 -m venv finetune_env`
3. Activate: `source finetune_env/bin/activate`
4. Install: `pip install torch` (CPU auto), then `pip install transformers datasets accelerate peft huggingface_hub`

### Linux
1. Clone/download project.
2. Create venv: `python3 -m venv finetune_env`
3. Activate: `source finetune_env/bin/activate`
4. Install: `pip install torch`, then `pip install transformers datasets accelerate peft huggingface_hub`

Activate venv for each session; it isolates dependencies.

## Running the Pipeline
1. Activate venv (see above).
2. Run script: `python fine.py` (runs full pipeline with prints).
3. Expected runtime: ~5-10 minutes (model load + training + evals).
4. Outputs: Step-by-step logs showing before/after changes. Saves model to `./finetuned_gemma_cyber`.

To test with real data, change `load_dataset` in Step 2 (e.g., use public HF datasets like "miracl/cqadupstack-cybersecurity").

## Code Explanation (fine.py Breakdown)
This script exemplifies data science workflow: data prep, model loading, training, evaluation.

- **Step 1 (Environment)**: Checks CPU setup (e.g., TensorFlow disabled for speed). Sets env vars for CPU-only.
- **Step 2 (Data)**: Creates/loads dataset. Here, simulated cybersecurity texts (real: fetch from HF). Prints stats.
- **Step 3 (Preprocessing)**: Tokenizes texts with Gemma's tokenizer. Adds labels for causal LM (self-supervised). Pads to max_length.
- **Step 4 (Model Loading)**: Downloads Gemma-2B via HuggingFace. Applies LoRA for efficiency (only 0.036% params trained).
- **Step 5-6 (Base Eval)**: Generates responses to prompts (phishing, malware, etc.). Shows pre-fine-tune knowledge.
- **Step 7 (Training)**: Uses Trainer with 2 epochs, train/val/test splits (e.g., 7/3/3). Monitors val loss per epoch; reduces loss over training.
- **Step 8 (Post-Eval)**: Evaluates loss on val/test sets, plus re-evaluates prompts. Shows improved loss and domain-specific responses.
- **Step 9 (Saving)**: Saves LoRA adapters for inference. Load back for predictions.

Key practices: Modular steps for learning, logging for transparency, CPU optimization.

## Results and Evaluation
From test run:
- **Dataset Splits**: Train 7, Val 3, Test 3 (ensures generalizable fine-tuning).
- **Pre-Fine-Tune**: Accurate general responses (Gemma's base knowledge, no domain-specific training).
- **Training Progress**: 2 epochs, train loss reduced from initial ~0.56 to 0.48, val loss ~0.51 (minimal overfitting).
- **Post-Fine-Tune**: Refined responses (e.g., malware: 'viruses, worms, Trojans' vs. general categories; loss 0.53 on test set).
- Runtime: ~8 mins on CPU (model load + training + evals).

This demonstrates controlled fine-tuning: loss minimization, data splits prevent overfit, CPU efficiency for students. See generated files below.

## Output Directories and Files Explanation
Fine-tuning generates two key directories: `./results` (training checkpoints/artifacts) and `./finetuned_gemma_cyber` (saved model for inference).Understanding these helps load models, resume training, or debug. All files are CPU-compatible, no CUDA deps.

### `./results` Directory (Training Checkpoints and Artifacts)
This is created during training for monitoring/resuming. Contains everything needed to restart fine-tuning or analyze performance.

- **adapter_config.json** (Small JSON, ~888 bytes): Configuration for LoRA adapters (e.g., rank r=8, target modules, alpha=16). Alpha is a scaling parameter that controls how strongly the LoRA adapter's learned updates influence the original model, with alpha=16 and rank=8 giving a 2× amplification of the adapter's modifications.Tells PEFT how to apply trainable weights. Essential for loading saved model correctly.
- **adapter_model.safetensors** (SafeTensors file, ~3.7MB): The trained LoRA weights (921,600 parameters). Quantized for safety/speed, stores delta updates to base model. For resume/inference, load with PEFT.
- **chat_template.jinja** (Template file, ~594 bytes): Jinja2 template for chat-based interactions (e.g., <|user|> message <|assistant|>). Defines conversation format; not present in base Gemma but added for trainer. Used for structured prompts (e.g., "User: What is phishing? Assistant:").
- **optimizer.pt** (PyTorch state, ~7.4MB): Adam optimizer state (moments, step count). Critical for resuming training from exact point (avoid restarting from scratch).
- **rng_state.pth** (PyTorch state, ~14KB): Random number generator state (torch manual seed). Ensures reproducibility; if omitted, resume runs might differ.
- **scheduler.pt** (PyTorch state, ~1.5KB): Learning rate scheduler state (step, decay). Matches TrainingArguments; reload for consistent LR.
- **special_tokens_map.json** (JSON, ~550 bytes): Maps special tokens (e.g., PAD, EOS, BOS, UNK). Base Gemma has none extra, so minimal; used by tokenizer.
- **tokenizer.json** (JSON, ~34MB): Full tokenizer data (vocab, merges, scores). Identical to base but contains tie to EOS PAD. Downloaded once; reuse for efficiency.
- **tokenizer.model** (Binary, ~4.2MB): Gemma's SentencePiece model. Core for tokenization; very fast.
- **tokenizer_config.json** (JSON, ~42KB): Tokenizer settings (e.g., pad to EOL, splits, model type). Includes chat_template ref; adjust for custom prompts.
- **trainer_state.json** (JSON, ~794 bytes): Training history (epochs, steps, logs). Shows loss per step/epoch; useful for plots or analysis.
- **training_args.bin** (Binary, ~5.7KB): Pickled TrainingArguments (batch size, LR, etc.). Reload args for consistent code reuse.

**Usage**: To resume training, load base model, apply adapter, start Trainer with these files. For analysis, parse trainer_state for metrics. Total size ~50MB; delete unneeded for space.

### `./finetuned_gemma_cyber` Directory (Saved Fine-Tuned Model)
This is the deployable model: Base Gemma + trained LoRA adapters. Use for inference without retraining. Base weights are external (fetched), so adapters make it lightweight (~3.7MB).

- **adapter_config.json**: Same as results; LoRA config.
- **adapter_model.safetensors**: Same; trained adapters. Key for fine-tuned behavior.
- **chat_template.jinja**: Same; for Chat completion style.
- **config.json** (JSON, ~627 bytes): Model config (layers=18, heads=16, vocab=256,000, etc.). Matches base Gemma; no changes.
- **generation_config.json** (JSON, ~137 bytes): Generation params (max new tokens=100, do_sample=False, etc.). From fine.py; controls output length/repetition.
- **model-00001-of-00002.safetensors** (Binary, ~4.95GB), **model-00002-of-00002.safetensors** (~67MB): Base model weights (Gemma-2B). Not overwritten; referenced from HuggingFace. For full offline use, download these.
- **special_tokens_map.json**: Same; token mappings.
- **tokenizer.json**: Same; tokenizer data.
- **tokenizer.model**: Same; SentencePiece model.
- **tokenizer_config.json**: Same; config.

**Usage**: Load with `from peft import AutoPeftModelForCausalLM`;
model = AutoPeftModelForCausalLM.from_pretrained("./finetuned_gemma_cyber", device_map="cpu");
tokenizer = AutoTokenizer.from_pretrained("./finetuned_gemma_cyber");
inputs = tokenizer("What is phishing?", return_tensors="pt"); outputs = model.generate(**inputs);
response = tokenizer.decode(outputs[0]);
Test in fine.py's evaluate_model(). Focus on adapter_model for domain knowledge; base is generic.

These files demonstrate full fine-tuning lifecycle: Train (results), Deploy (finetuned). Combine with venv/README for student projects.

## Contributing
1. Fork repo.
2. Create feature branch: `git checkout -b feature/your-idea`
3. Code changes (e.g., add real dataset, extend evals).
4. Test: `python fine.py`, update README if needed.
5. Commit/PR with description.

Ideas: Support real HF datasets, add metrics plots, experiment with quantization.

## Concepts Glossary with Examples
Detailed explanations and examples for key concepts in this guide.

- **Fine-Tuning**: Adapting a pre-trained model to a specific task by updating its weights on new data. Unlike training from scratch, it leverages general knowledge. Example: Pre-trained Gemma understands language, fine-tuned on cybersecurity texts for better threat explanations. In `fine.py`, fine-tuning on 7 examples reduces loss from ~0.56 to 0.48, making responses more precise (e.g., listing malware types accurately).

- **Resumption**: Continuing training from a checkpoint without restarting. Saves time and resources. Example: If interrupted, use `./results` files (optimizer.pt for state, trainer_state.json for history) to resume exactly where it left off, avoiding recomputation of completed epochs.

- **LoRA (Low-Rank Adaptation)**: Efficient fine-tuning by training small low-rank matrices added to base weights, reducing parameters. Example: Gemma's 2.5B params -> 921K trained (~0.036%), enabling CPU fine-tuning. Without LoRA, full update would be memory-intensive; here, it runs on standard laptops.

- **Quantization**: Reducing weight precision for smaller models and faster inference. Trade-off: Slight accuracy drop for efficiency. Example: GPTQ or BitsAndBytes 4-bit quantization cuts memory by 75% but may increase loss by 5-10%; useful for deploying fine-tuned Gemma on devices with limited RAM.

- **Gradient Accumulation**: Accumulating gradients over multiple mini-batches before updating, simulating larger batch sizes. Example: `gradient_accumulation_steps=4` in `fine.py` mimics batch size 8 with effective size 2, critical for CPU stability (avoiding memory crashes).

- **Mixed Precision**: Using FP16/BF32 for faster training (half the memory, double the speed). Example: Enable on GPU with `fp16=True`, but skipped in pipeline for CPU (unsupported). On GPU, it reduces training time 2x while preserving accuracy.

- **Val/Validation Set**: Data subset used during training to monitor overfitting; not used for weight updates. Example: In `fine.py`, val set (3 samples) tracked loss per epoch; if increasing, adjust epochs/lr. Prevents model from memorizing train data, ensuring generalization.

- **Test Set**: Held-out data for final evaluation post-training. Unseen, measures real-world performance. Example: Test loss 0.53 in `fine.py` indicates domain adaptation; if higher than val, data distribution mismatch.

- **Overfitting**: Model learns train data too well, performing poorly on new data. Mitigated by splits/lr. Example: Val loss stable while train decreases shows good fit; rising val signals overfitting, so stop or add dropout.

- **Self-Supervised Learning**: Learning from input without labels (e.g., causal LM predicts next word). Example: In `fine.py`, texts tokenized and labels set to input IDs; training minimizes surprise at next token prediction on cybersecurity corpus.

- **CPU Fine-Tuning**: Training models without GPU/TPU. Slower but accessible. Example: Pipeline uses 8 secs per step but completes in 8 mins total; contrasts with GPU (seconds total), but enables local experimentation without cloud costs.

- **PEFT (Parameter-Efficient Fine-Tuning)**: Methods like LoRA for tuning subsets. Example: PEFT's LoraConfig wraps Gemma, training only adapters while freezing base model; saves days of full fine-tuning time.

- **SafeTensors**: PyTorch format for secure model weights (no code execution risks). Example: `adapter_model.safetensors` stores trained LoRA; load with `safetensors` library for safety/inference.

These concepts illustrate pipeline mechanics; experiment in `fine.py` for hands-on learning.

## License
MIT License - Free for educational/research use. See LICENSE file.

Attribution: Based on Hugging Face Transformers, PEFT for LoRA. Credit to data science community for best practices.
