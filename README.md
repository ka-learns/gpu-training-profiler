# GPU Training Profiler

**Figure out why your training is slow in about 5 minutes.**

Stop guessing about performance issues. This tool profiles your GPU training and tells you exactly what's wrong whether its data loading, communication overhead, or something else.

## Why use this?

- **Finds real issues** - Not just generic metrics, but actual bottlenecks
- **Super easy** - Add 3 lines of code, run for 100 steps, done
- **Saves money** - Even finding one issue can save thousands in GPU costs
- **Actionable** - Gives you code examples to fix problems

## Install
```bash
pip install gpu-training-profiler
```

Or from source:
```bash
git clone https://github.com/ka-learns/gpu-training-profiler
cd gpu-training-profiler
pip install -e .
```

## Quick start

Add this to your training code:
```python
from gpu_profiler import GPUProfiler

profiler = GPUProfiler()

# Wrap your training loop
for step, batch in profiler.profile(dataloader, max_steps=100):
    loss = model(batch)
    
    profiler.backward(loss)  # instead of loss.backward()
    profiler.step(optimizer)  # instead of optimizer.step()

# See what's slow
profiler.print_report()
```

That's it. Run your training for about 100 steps and you'll get a report.

## What you get
```
================================================================================
GPU TRAINING PROFILER - PERFORMANCE REPORT
================================================================================

SUMMARY
--------------------------------------------------------------------------------
Steps profiled:      90 (warmup: 10)
GPUs:                16
Avg step time:       6234ms
Std deviation:       517ms (8.3%)

TIME BREAKDOWN
--------------------------------------------------------------------------------
GPU Compute:         73.4%
Communication:       25.9%  <- This is high!
Data Loading:        0.7%

ISSUES FOUND
--------------------------------------------------------------------------------
1. [HIGH] COMMUNICATION OVERHEAD (25.9% of time)

RECOMMENDATIONS
--------------------------------------------------------------------------------
1. Increase DDP bucket size

   model = DDP(
       model,
       device_ids=[local_rank],
       bucket_cap_mb=100,  # default is 25
       gradient_as_bucket_view=True
   )

2. Use gradient accumulation to sync less often

   for i, batch in enumerate(dataloader):
       loss = model(batch) / 4
       loss.backward()
       
       if (i + 1) % 4 == 0:
           optimizer.step()
           optimizer.zero_grad()

================================================================================
Full results saved to: ./profiler_results/results.json
================================================================================
```

## Common issues it finds

### Data loading is slow (>10% of time)
**Fix:** Increase `num_workers` in your DataLoader
```python
DataLoader(dataset, batch_size=32, num_workers=4, pin_memory=True)
```

### Communication overhead is high (>20%, multi-GPU only)
**Fix 1:** Increase DDP bucket size (see example above)

**Fix 2:** Use gradient accumulation to reduce sync frequency

### GPU utilization is low (<60%)
This usually means data loading or communication is the problem. Fix those first.

### High variance (>15%)
Means your step times are unpredictable. Could be network issues, CPU throttling, or other intermittent problems.

## Examples

Check out the `examples/` folder:
- `pytorch_ddp_example.py` - Basic multi-GPU training
- `huggingface_example.py` - Using with Transformers
- `single_gpu_example.py` - Works on single GPU too

## FAQ

**Does this slow down training?**  
Barely. Maybe 1% overhead. We're careful about when we call `torch.cuda.synchronize()`.

**Do I need multiple GPUs?**  
Nope, works fine with single GPU. But the communication overhead checks only apply to multi-GPU setups.

**Can I use this in production?**  
Sure! Some teams should run this monthly to catch regressions.

**Does it work with DeepSpeed/FSDP?**  
Not yet, just DDP for now. PRs welcome!

## How it works

We time each part of your training loop:
- **Data loading** - Time between getting batches
- **Forward pass** - Time in model forward
- **Backward pass** - Time computing gradients
- **Optimizer step** - Time updating weights (includes all-reduce for DDP)

Then we look at the percentages and flag anything unusual.

## Background

This tool came out of my own idea after seeing so many engineers debugging slow training runs. They spent way too much money on jobs that were misconfigured. 

I wrote a [detailed blog post](https://ka-learns.blogspot.com) about the research behind this tool and how systematic performance profiling can prevent wasted GPU spend.

## Contributing

Found a bug? Have an idea? PRs welcome!

See `CONTRIBUTING.md` for guidelines.

## License

MIT - see `LICENSE`

## Acknowledgments

Built with insights from:
- NVIDIA's distributed training documentation
- PyTorch DDP best practices
- Feedback from ML engineers fighting slow training runs