import os
import torch
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# --- 1. ASK FOR STEPS AT START ---
print("\n" + "="*30)
user_steps = input("How many steps do you want to train for? (e.g., 500 or 5000): ")
user_steps = int(user_steps) # Convert your text input into a number
print(f"Targeting {user_steps} steps. Initializing GPU...")
print("="*30 + "\n")

# --- 2. HARDWARE CLEANUP ---
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
import torch._dynamo
torch._dynamo.config.disable = True
torch.cuda.empty_cache() 

# --- 3. LOAD MODEL ---
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3.1-8b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# --- 4. FAST LoRA ---
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
)

# --- 5. DATA PREP ---
dataset = load_dataset("json", data_files="dataset.json", split="train")

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs      = examples["output"]
    texts = [f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{i}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{o}<|eot_id|>" 
             for i, o in zip(instructions, outputs)]
    return { "text" : texts }

dataset = dataset.map(formatting_prompts_func, batched = True)

# --- 6. THE TRAINER (Using your choice!) ---
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    packing = False,      
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        
        # --- YOUR INPUT GOES HERE ---
        max_steps = user_steps, 
        
        learning_rate = 2e-4,
        fp16 = False,
        bf16 = True,
        optim = "adamw_8bit",
        logging_steps = 1,
        output_dir = "outputs",
        save_steps = 250,
        report_to = "none",
    ),
)

# --- 7. RUN ---
print(f"\n--- STARTING TRAINING FOR {user_steps} STEPS ---")
trainer.train()

# --- 8. SAVE ---
model.save_pretrained("my_fast_ai")
tokenizer.save_pretrained("my_fast_ai")
print(f"\nDone! Trained for {user_steps} steps and saved to 'my_fast_ai'")
