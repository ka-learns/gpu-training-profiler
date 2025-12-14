"""
Example using the profiler with Hugging Face Transformers.
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
from gpu_profiler import GPUProfiler


def main():
    # Load a small model
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=2
    ).cuda()
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    # Get some data
    dataset = load_dataset("imdb", split="train[:1000]")
    
    def tokenize(batch):
        return tokenizer(
            batch["text"], 
            truncation=True, 
            padding="max_length", 
            max_length=128
        )
    
    dataset = dataset.map(tokenize, batched=True)
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    
    # Manual training loop
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    
    # Set up profiler
    profiler = GPUProfiler(warmup_steps=5)
    
    model.train()
    for step, batch in profiler.profile(dataloader, max_steps=50):
        # Move to GPU
        input_ids = batch["input_ids"].cuda()
        attention_mask = batch["attention_mask"].cuda()
        labels = batch["label"].cuda()
        
        # Forward
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        
        # Backward and step
        profiler.backward(loss)
        profiler.step(optimizer)
        
        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
    
    profiler.print_report()


if __name__ == "__main__":
    main()