"""
GPU Training Profiler

Dead simple profiler for finding bottlenecks in distributed training.
Wrap your training loop, run for about 100 steps, get a report.
"""

import time
import torch
import torch.distributed as dist
from pathlib import Path
import json
from typing import Optional, Iterator


class GPUProfiler:
    """
    Profile your GPU training to find bottlenecks.
    
    Basic usage:
        profiler = GPUProfiler()
        
        for step, batch in profiler.profile(dataloader, max_steps=100):
            loss = model(batch)
            profiler.backward(loss)
            profiler.step(optimizer)
        
        profiler.print_report()
    """
    
    def __init__(self, warmup_steps=10, output_dir="./profiler_results"):
        self.warmup_steps = warmup_steps
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Figure out if we're doing distributed training
        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.is_distributed = True
        else:
            self.rank = 0
            self.world_size = 1
            self.is_distributed = False
        
        # Storage for metrics
        self.step_metrics = []
        self.current_step = 0
        
        # Timing variables - yeah this is a bit ugly but it works
        self._step_start = None
        self._data_time = None
        self._forward_start = None
        self._forward_time = None
        self._backward_time = None
        self._loss = None
    
    def profile(self, dataloader: Iterator, max_steps: Optional[int] = None):
        """
        Wrap your dataloader with this to automatically time data loading.
        
        Args:
            dataloader: Your training dataloader
            max_steps: Stop after this many steps (useful for quick profiling)
        """
        for step, batch in enumerate(dataloader):
            if max_steps and step >= max_steps:
                break
            
            # Track how long data loading took
            if self._step_start is not None:
                torch.cuda.synchronize()
                self._data_time = time.perf_counter() - self._step_start
            
            self._step_start = time.perf_counter()
            self._forward_start = time.perf_counter()
            self.current_step = step
            
            yield step, batch
    
    def backward(self, loss):
        """
        Call this instead of loss.backward() so we can time it.
        
        Args:
            loss: Your loss tensor (or scalar)
        """
        # Time forward pass
        torch.cuda.synchronize()
        self._forward_time = time.perf_counter() - self._forward_start
        
        # Save loss for reporting
        if torch.is_tensor(loss):
            self._loss = loss.item()
        else:
            self._loss = float(loss)
        
        # Time backward pass
        backward_start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        self._backward_time = time.perf_counter() - backward_start
    
    def step(self, optimizer):
        """
        Call this instead of optimizer.step() so we can time it.
        This is where all-reduce happens in DDP, so timing here captures communication.
        
        Args:
            optimizer: Your optimizer
        """
        opt_start = time.perf_counter()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        opt_time = time.perf_counter() - opt_start
        
        # Calculate total step time
        total_time = time.perf_counter() - self._step_start
        
        # Record everything (skip warmup steps)
        if self.current_step >= self.warmup_steps:
            self.step_metrics.append({
                'step': self.current_step,
                'total_time': total_time,
                'data_time': self._data_time if self._data_time else 0,
                'forward_time': self._forward_time,
                'backward_time': self._backward_time,
                'optimizer_time': opt_time,
                'loss': self._loss
            })
        
        # Reset for next iteration
        self._step_start = time.perf_counter()
        self._loss = None
    
    def _calculate_summary(self):
        """Crunch the numbers from all the steps we profiled"""
        if not self.step_metrics:
            return None
        
        # Calculate averages
        total_times = [m['total_time'] for m in self.step_metrics]
        avg_total = sum(total_times) / len(total_times)
        
        # Standard deviation (doing it manually, no numpy needed)
        mean = avg_total
        variance = sum((x - mean) ** 2 for x in total_times) / len(total_times)
        std = variance ** 0.5
        
        # Calculate percentage breakdown
        avg_data = sum(m['data_time'] for m in self.step_metrics) / len(self.step_metrics)
        avg_forward = sum(m['forward_time'] for m in self.step_metrics) / len(self.step_metrics)
        avg_backward = sum(m['backward_time'] for m in self.step_metrics) / len(self.step_metrics)
        avg_opt = sum(m['optimizer_time'] for m in self.step_metrics) / len(self.step_metrics)
        
        compute_pct = ((avg_forward + avg_backward) / avg_total) * 100
        comm_pct = (avg_opt / avg_total) * 100
        data_pct = (avg_data / avg_total) * 100
        
        return {
            'num_steps': len(self.step_metrics),
            'avg_step_time_ms': avg_total * 1000,
            'std_step_time_ms': std * 1000,
            'variance_pct': (std / avg_total) * 100,
            'compute_pct': compute_pct,
            'communication_pct': comm_pct,
            'data_loading_pct': data_pct,
            'world_size': self.world_size
        }
    
    def _analyze(self):
        """Figure out what's slowing things down and how to fix it"""
        summary = self._calculate_summary()
        if not summary:
            return None
        
        issues = []
        fixes = []
        
        # Check data loading
        if summary['data_loading_pct'] > 10:
            severity = 'HIGH' if summary['data_loading_pct'] > 20 else 'MEDIUM'
            issues.append({
                'problem': 'Slow data loading',
                'severity': severity,
                'pct': summary['data_loading_pct']
            })
            fixes.append({
                'issue': 'data_loading',
                'what': 'Increase num_workers in your DataLoader',
                'example': 'DataLoader(dataset, batch_size=32, num_workers=4, pin_memory=True)'
            })
        
        # Check communication (only relevant for multi-GPU)
        if self.world_size > 1 and summary['communication_pct'] > 20:
            severity = 'HIGH' if summary['communication_pct'] > 30 else 'MEDIUM'
            issues.append({
                'problem': 'High communication overhead',
                'severity': severity,
                'pct': summary['communication_pct']
            })
            
            # Suggest DDP bucket size increase
            fixes.append({
                'issue': 'communication',
                'what': 'Increase DDP bucket size',
                'example': '''model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=100,  # default is 25
    gradient_as_bucket_view=True
)'''
            })
            
            # Suggest gradient accumulation
            fixes.append({
                'issue': 'communication',
                'what': 'Use gradient accumulation to sync less often',
                'example': '''# Accumulate gradients over 4 batches
for i, batch in enumerate(dataloader):
    loss = model(batch) / 4
    loss.backward()
    
    if (i + 1) % 4 == 0:
        optimizer.step()
        optimizer.zero_grad()'''
            })
        
        # Check if GPU is underutilized
        if summary['compute_pct'] < 60:
            issues.append({
                'problem': 'Low GPU utilization',
                'severity': 'HIGH',
                'pct': summary['compute_pct']
            })
            fixes.append({
                'issue': 'gpu_util',
                'what': 'GPU is idle too much - fix data loading or communication first',
                'example': None
            })
        
        # Check variance
        if summary['variance_pct'] > 15:
            issues.append({
                'problem': 'High step time variance',
                'severity': 'MEDIUM',
                'pct': summary['variance_pct']
            })
            fixes.append({
                'issue': 'variance',
                'what': 'Check for network issues or CPU throttling',
                'example': None
            })
        
        return {
            'summary': summary,
            'issues': issues,
            'fixes': fixes
        }
    
    def print_report(self):
        """Print a human-readable report. Only rank 0 prints to avoid spam."""
        if self.rank != 0:
            return
        
        analysis = self._analyze()
        if not analysis:
            print("No metrics collected yet - did you run any training steps?")
            return
        
        summary = analysis['summary']
        
        print("\n" + "=" * 80)
        print("GPU TRAINING PROFILER - PERFORMANCE REPORT")
        print("=" * 80)
        print()
        
        # Basic stats
        print("SUMMARY")
        print("-" * 80)
        print(f"Steps profiled:      {summary['num_steps']} (warmup: {self.warmup_steps})")
        print(f"GPUs:                {summary['world_size']}")
        print(f"Avg step time:       {summary['avg_step_time_ms']:.1f}ms")
        print(f"Std deviation:       {summary['std_step_time_ms']:.1f}ms ({summary['variance_pct']:.1f}%)")
        print()
        
        # Where is time being spent?
        print("TIME BREAKDOWN")
        print("-" * 80)
        print(f"GPU Compute:         {summary['compute_pct']:.1f}%")
        if self.world_size > 1:
            print(f"Communication:       {summary['communication_pct']:.1f}%")
        print(f"Data Loading:        {summary['data_loading_pct']:.1f}%")
        print()
        
        # Issues found
        if analysis['issues']:
            print("ISSUES FOUND")
            print("-" * 80)
            for i, issue in enumerate(analysis['issues'], 1):
                marker = "[HIGH]" if issue['severity'] == 'HIGH' else "[MEDIUM]"
                print(f"{i}. {marker} {issue['problem'].upper()} ({issue['pct']:.1f}% of time)")
            print()
        else:
            print("No major issues found! Your training looks pretty good.")
            print()
        
        # Recommendations
        if analysis['fixes']:
            print("RECOMMENDATIONS")
            print("-" * 80)
            for i, fix in enumerate(analysis['fixes'], 1):
                print(f"{i}. {fix['what']}")
                if fix['example']:
                    print()
                    for line in fix['example'].split('\n'):
                        print(f"   {line}")
                print()
        
        # Save results
        self._save_results()
        print(f"Full results saved to: {self.output_dir / 'results.json'}")
        print("=" * 80 + "\n")
    
    def _save_results(self):
        """Save everything to JSON for later analysis"""
        if self.rank != 0:
            return
        
        analysis = self._analyze()
        if not analysis:
            return
        
        # Include last 100 steps of raw data
        raw_data = self.step_metrics[-100:] if len(self.step_metrics) > 100 else self.step_metrics
        
        output = {
            'summary': analysis['summary'],
            'issues': analysis['issues'],
            'recommendations': analysis['fixes'],
            'raw_metrics': raw_data
        }
        
        with open(self.output_dir / 'results.json', 'w') as f:
            json.dump(output, f, indent=2)