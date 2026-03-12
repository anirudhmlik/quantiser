import argparse
import math
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm

from bitnet.bitlinear import BitLinear
from convert_to_bitlinear import replace_linear_with_bitlinear, should_quantize

def get_dataloaders(tokenizer, batch_size=4, max_length=1024):
    """Load a subset of fineweb-edu for training."""
    print("Loading fineweb-edu sample dataset...")
    # Load a small sample for demonstration
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=max_length)
    
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text", "id", "dump", "url", "file_path", "language", "language_score", "token_count", "score", "int_score"])
    
    # Needs a custom collate function for iterable datasets if not using default
    def collate_fn(batch):
        input_ids = torch.stack([torch.tensor(item["input_ids"]) for item in batch])
        attention_mask = torch.stack([torch.tensor(item["attention_mask"]) for item in batch])
        # Causal LM standard: labels are input_ids shifted internally by the model, or just pass input_ids as labels
        labels = input_ids.clone()
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, collate_fn=collate_fn)
    return dataloader

def update_lambda(model, current_step, total_steps):
    """
    Update lambda factor for all BitLinear layers.
    lambda = min(2 * step / total_steps, 1)
    """
    lam = min(2.0 * current_step / total_steps, 1.0)
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.lambda_factor = lam
    return lam

def get_optimizer(model, current_step, total_steps):
    """
    Two-stage LR and Weight decay:
    First half: LR=1.5e-3, WD=0.1
    Second half: LR=1.0e-3, WD=0.0
    """
    if current_step < total_steps / 2:
        lr = 1.5e-3
        weight_decay = 0.1
    else:
        lr = 1e-3
        weight_decay = 0.0
        
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print(f"Loading original model {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    # Add a pad token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=None
    )
    
    print("Converting dense linear layers to QAT BitLinear layers...")
    model = replace_linear_with_bitlinear(model)
    model = model.to(device)
    
    # Just to confirm
    num_bitlinear = sum(1 for _ in model.modules() if isinstance(_, BitLinear))
    print(f"Replaced {num_bitlinear} projection layers with BitLinear.")
    
    model.train()
    
    dataloader = get_dataloaders(tokenizer, batch_size=args.batch_size, max_length=args.max_length)
    
    total_steps = args.max_steps
    step = 0
    
    # Simple explicit training loop
    optimizer = get_optimizer(model, step, total_steps)
    print("Starting QAT specific training loop...")
    
    pbar = tqdm(total=total_steps, desc="Training QAT")
    
    for batch in dataloader:
        if step >= total_steps:
            break
            
        # 1. Update lambda and potentially optimizer
        lam = update_lambda(model, step, total_steps)
        
        # Check if we crossed the half-way mark to update optimizer stats
        if step == int(total_steps / 2):
            print("\nSwitching to Stage 2: LR=1e-3, WD=0.0")
            optimizer = get_optimizer(model, step, total_steps)
            
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        # Mixed precision for training speed
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda'), dtype=torch.float16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        optimizer.zero_grad()
        
        pbar.update(1)
        pbar.set_postfix({'loss': loss.item(), 'lambda': lam})
        step += 1
        
    pbar.close()
    
    print(f"Saving QAT fine-tuned model to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # We must save the state dict since BitLinear is a custom class unresolvable by AutoModel
    torch.save(model.state_dict(), os.path.join(args.output_dir, "qat_model_state.pt"))
    tokenizer.save_pretrained(args.output_dir)
    print("Training complete! You can use custom inference scripts to reload this state dictionary.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./models/falcon-rw-1b-original")
    parser.add_argument("--output-dir", type=str, default="./models/falcon-rw-1b-qat")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=5000, help="Number of training batches to process")
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    train(args)
