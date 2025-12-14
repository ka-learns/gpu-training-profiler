"""
Simple example showing how to use the profiler with PyTorch DDP.

To run:
    torchrun --nproc_per_node=2 pytorch_ddp_example.py
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

# Our profiler
from gpu_profiler import GPUProfiler


def setup_ddp():
    """Standard DDP setup"""
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank


def main():
    local_rank = setup_ddp()
    
    # Simple model
    model = nn.Sequential(
        nn.Linear(512, 1024),
        nn.ReLU(),
        nn.Linear(1024, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    ).cuda()
    
    # Wrap in DDP
    model = DDP(model, device_ids=[local_rank])
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # Dummy data
    X = torch.randn(10000, 512)
    y = torch.randint(0, 10, (10000,))
    dataset = TensorDataset(X, y)
    
    sampler = DistributedSampler(dataset)
    dataloader = DataLoader(
        dataset, 
        batch_size=64, 
        sampler=sampler,
        num_workers=2
    )
    
    # Set up profiler
    profiler = GPUProfiler()
    
    # Training loop
    model.train()
    for step, (batch_x, batch_y) in profiler.profile(dataloader, max_steps=100):
        batch_x = batch_x.cuda()
        batch_y = batch_y.cuda()
        
        # Forward pass
        outputs = model(batch_x)
        loss = nn.functional.cross_entropy(outputs, batch_y)
        
        # Backward pass - use profiler's method
        profiler.backward(loss)
        
        # Optimizer step - use profiler's method
        profiler.step(optimizer)
        
        if step % 20 == 0 and local_rank == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")
    
    # Print the report
    profiler.print_report()


if __name__ == "__main__":
    main()