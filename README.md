# Prediction-to-Policy Integration for GPU Clusters

**Closing the Loop: From Calibrated Predictions to Adaptive GPU Policies via eBPF Integration**

## Overview

This repository contains research on bridging the gap between predictive ML models and runtime policy enforcement in GPU clusters.

### The Problem

Current GPU schedulers are **reactive**—they respond to observed behavior rather than anticipating it:

```
Job Arrives → Execute → Observe Behavior → Adjust Policy
                                ↓
                        [Too Late: damage done]
```

### Our Solution

We close the loop with **predictive policy enforcement**:

```
Job Arrives → Predict Behavior → Set Policy → Execute → Validate
      ↓              ↓                ↓           ↓          ↓
 [Features]    [Calibrated      [gpu_ext     [Optimal   [Improve
               predictions]     eBPF hooks]  execution]  models]
```

## Key Contributions

1. **Predictive Integration**
   - Sub-5ms prediction latency at job submission
   - Calibrated confidence intervals (ECE ≤ 0.041)
   - Prediction-driven scheduling decisions

2. **gpu_ext eBPF Integration**
   - Translation of predictions to policy configurations
   - Real-time policy enforcement at the driver level
   - Observable feedback for model improvement

3. **LLM Inference Routing**
   - Prefill/decode phase prediction
   - Memory fragmentation forecasting
   - Intelligent worker routing

## Repository Structure

```
.
├── tex/                    # LaTeX paper source
├── code/
│   ├── policy/            # Policy generation logic
│   ├── integration/       # gpu_ext bridge code
│   └── evaluation/        # Benchmarks and analysis
├── data/
│   ├── raw/               # Telemetry traces
│   └── processed/         # Feature datasets
├── artifacts/             # Model checkpoints, configs
├── figures/               # Paper figures
└── notebooks/             # Analysis notebooks
```

## Related Work

This is Paper 3 in a research series:

| Paper | Focus | Repository |
|-------|-------|------------|
| Paper 1 | Calibration Benchmark | [Calibrated-Queue-Delay-Prediction](https://github.com/espirado/Calibrated-Queue-Delay-Prediction) |
| Paper 2 | SLOs & Operational Integration | [Reliability-First-Queue-Risk](https://github.com/espirado/Reliability-First-Queue-Risk) |
| **Paper 3** | **Prediction-to-Policy Loop** | **This repository** |

Also see: [VGAC Platform](https://github.com/espirado/vgac) - The observability platform implementation.

## Author

**Andrew Espira** (ORCID: [0009-0002-9196-8094](https://orcid.org/0009-0002-9196-8094))

Department of Data Science, Saint Peter's University

## Status

🚧 **Work in Progress**

## License

MIT License

