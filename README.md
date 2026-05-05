# Edge-Bench: NPU & CPU Performance Profiler

A lightweight benchmarking suite designed to profile LLM inference performance on local hardware. Developed specifically to test efficiency on the **Snapdragon X Elite (ARM64)** architecture.

## 🚀 Key Features
- **Inference Metrics**: Tracks Throughput (Tokens/sec), Latency (ms), and Memory Delta (MB).
- **Automated Logging**: Saves every run to a local CSV for long-term performance tracking.
- **Visualization**: Generates performance stability charts using Matplotlib.
- **Modular Design**: Separates the profiling engine from the execution orchestrator.

## 📊 Sample Metrics (CPU Baseline)
| Metric | Average Value |
| :--- | :--- |
| **Throughput** | ~20 - 45 Tokens/sec |
| **Latency** | ~660 - 1500 ms |
| **Memory Delta** | ~2.5 MB |

## 🛠️ Tech Stack
- **Language**: Python 3.12+
- **AI Frameworks**: PyTorch, Hugging Face Transformers
- **Monitoring**: Psutil
- **Data Science**: Pandas, Matplotlib