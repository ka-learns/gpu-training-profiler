"""
Example showing the profiler works on single GPU too.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from gpu_profiler import GPUProfiler


def main():
    # Simple model
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    ).cuda()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Dummy data
    X = torch.randn(5000, 128)
    y = torch.randint(0, 10, (5000,))
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)
    
    # Set up profiler
    profiler = GPUProfiler()
    
    # Training loop
    model.train()
    for step, (batch_x, batch_y) in profiler.profile(dataloader, max_steps=100):
        batch_x = batch_x.cuda()
        batch_y = batch_y.cuda()
        
        outputs = model(batch_x)
        loss = nn.functional.cross_entropy(outputs, batch_y)
        
        profiler.backward(loss)
        profiler.step(optimizer)
        
        if step % 20 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
    
    profiler.print_report()


if __name__ == "__main__":
    main()