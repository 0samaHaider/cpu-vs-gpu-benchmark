# CPU vs Google Colab GPU Benchmark

A practical performance comparison between a personal laptop's CPU and a Google Colab NVIDIA GPU using identical PyTorch workloads.

## Overview

This project measures the performance difference between local CPU computing and cloud GPU computing.

Both environments run the same workloads and configurations to make the comparison as fair as possible.

**The results demonstrate a significant performance advantage from the Google Colab GPU over the laptop CPU for the workloads tested.** Actual measurements, comparison charts, and summaries are available in the `results/` folder.

## Project Structure

```text
cpu-vs-gpu-benchmark/
├── local_cpu_benchmark.ipynb
├── google_colab_gpu_benchmark.ipynb
├── comparison.ipynb
├── results/
│   ├── benchmark JSON files
│   ├── comparison charts
│   └── summary reports
└── README.md
```

## Workloads

Two workloads were used:

- **Matrix Multiplication:** Measures computational performance using large float32 matrices.
- **Neural Network Training:** Measures training time and throughput using a PyTorch MLP on a synthetic classification dataset.

The comparison includes execution time, throughput, memory usage, utilization, training loss, and estimated costs where available.

## Results

The benchmark results are included in the `results/` folder.

They contain the measurements from both environments, performance comparison charts, and summary reports.

The results show how GPU acceleration can reduce computation time, particularly for computationally intensive operations such as matrix multiplication.

## Reproducibility

You can reproduce the experiment using your own computer and Google Colab.

1. Clone this repository:

   ```bash
   git clone https://github.com/0samaHaider/cpu-vs-gpu-benchmark.git
   cd cpu-vs-gpu-benchmark
   ```

2. Install the required Python packages:

   ```bash
   pip install torch numpy pandas matplotlib psutil jupyter
   ```

3. Open `local_cpu_benchmark.ipynb` and run all cells on your laptop. This notebook runs the benchmark using your CPU.

4. Upload `google_colab_gpu_benchmark.ipynb` to Google Colab, select a GPU runtime (T4 if available), and run all cells.

5. Save the generated JSON files inside the `results/` folder.

6. Open and run `comparison.ipynb` to generate your own comparison tables and charts.

For a fair comparison, use the same workload configuration in both environments. Record the hardware and software versions, and consider repeating the experiments to account for performance variations.

## Limitations

Results depend on hardware specifications, available GPU models, system load, software versions, and runtime conditions. The measurements represent these particular workloads and should not be treated as universal CPU-to-GPU performance ratios.

---

**Built with Python, PyTorch, Jupyter Notebook, and Google Colab.**
