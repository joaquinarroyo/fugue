"""
Helper modules for GPU concurrency benchmark framework.

Modules:
- artifacts: Saving experiment results and master CSVs
- hardware: GPU monitoring via NVML (utilization, memory, power)
- mps: CUDA MPS (Multi-Process Service) management
- registries: Experiment configs, model and dataset factories
- splitting: Data splitting for CV and holdout experiments
- train_core: Core training loop with metric collection
- utils: Common utilities (seeds, filesystem, device selection)
"""
