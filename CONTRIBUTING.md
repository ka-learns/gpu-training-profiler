# Contributing to GPU Training Profiler

Thank you for your interest in contributing!

## Getting Started

1. Fork the repo
2. Clone your fork: `git clone https://github.com/ka-learns/gpu-training-profiler`
3. Create a branch: `git checkout -b my-feature`
4. Install in dev mode: `pip install -e ".[dev]"`

## Code Style

- Run `black` for formatting: `black gpu_profiler/ examples/`
- Run `flake8` for linting: `flake8 gpu_profiler/`
- Keep it simple - readability over cleverness

## Testing

Run tests with:
```bash
pytest tests/
```

## Pull Requests

- Make sure tests pass
- Add tests for new features
- Update README if adding functionality
- Keep PRs focused (one feature per PR)

## Reporting Issues

Use GitHub issues for:
- Bug reports
- Feature requests
- Questions about usage

Please include:
- Your environment (Python version, PyTorch version, GPU type)
- Minimal code to reproduce the issue
- Error messages if applicable

## Feature Requests

Before requesting a feature, check if it's already in the issues. If not:
1. Describe the use case
2. Explain why existing features don't work
3. Suggest an API if you have ideas

## Code of Conduct

As long as you are trying to make training faster.