"""
GPU Training Profiler

A simple tool for finding performance bottlenecks in GPU training.
"""

from .profiler import GPUProfiler

__version__ = "0.1.0"
__all__ = ["GPUProfiler"]