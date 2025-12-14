"""
Basic tests for the profiler.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from gpu_profiler import GPUProfiler


def test_basic_profiling():
    """Test that basic profiling works"""
    # Simple model
    model = nn.Linear(10, 2).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Dummy data
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=10)
    
    # Profile
    profiler = GPUProfiler(warmup_steps=2)
    
    for step, (batch_x, batch_y) in profiler.profile(dataloader, max_steps=10):
        batch_x = batch_x.cuda()
        batch_y = batch_y.cuda()
        
        outputs = model(batch_x)
        loss = nn.functional.cross_entropy(outputs, batch_y)
        
        profiler.backward(loss)
        profiler.step(optimizer)
    
    # Check we collected metrics
    assert len(profiler.step_metrics) > 0
    
    # Check summary works
    summary = profiler._calculate_summary()
    assert summary is not None
    assert 'avg_step_time_ms' in summary
    assert 'compute_pct' in summary
    
    print("Basic profiling test passed")


def test_analysis():
    """Test that analysis produces results"""
    model = nn.Linear(10, 2).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=10)
    
    profiler = GPUProfiler(warmup_steps=2)
    
    for step, (batch_x, batch_y) in profiler.profile(dataloader, max_steps=10):
        batch_x = batch_x.cuda()
        batch_y = batch_y.cuda()
        outputs = model(batch_x)
        loss = nn.functional.cross_entropy(outputs, batch_y)
        profiler.backward(loss)
        profiler.step(optimizer)
    
    analysis = profiler._analyze()
    assert analysis is not None
    assert 'summary' in analysis
    assert 'issues' in analysis
    assert 'fixes' in analysis
    
    print("Analysis test passed")


if __name__ == "__main__":
    test_basic_profiling()
    test_analysis()
    print("\nAll tests passed!")