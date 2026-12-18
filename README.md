# CPU vs Google Colab GPU Benchmark

A small, reproducible experiment that compares the **CPU of a personal laptop** with a **Google Colab NVIDIA GPU** (T4 if available) on the *identical* PyTorch workload.

```
cpu-vs-gpu-benchmark/
├── local_cpu_benchmark.ipynb        # run on your laptop (CPU only)
├── google_colab_gpu_benchmark.ipynb # run on Google Colab (GPU)
├── comparison.ipynb                 # loads both JSON files, validates, charts, summary
├── results/                         # put both JSON result files here
│   ├── local_cpu_results.json       # produced by notebook 1
│   └── colab_gpu_results.json       # produced by notebook 2
└── README.md
```

No benchmark results are included: the `results/` folder is empty until you run the experiments.

## 1. Objective

Measure how much faster a cloud GPU is than a laptop CPU for the same machine-learning workloads, using actual measurements: execution time, training time, throughput, memory, utilization, final loss and estimated cost.

## 2. Methodology

Both notebooks contain **byte-identical** configuration and workload code. The comparison notebook refuses to compare results if the configuration (stored with a SHA-256 hash in each JSON) differs.

**Workload A: matrix multiplication.** Two 4096x4096 float32 matrices (seeded) are multiplied 10 times after 2 untimed warm-up multiplications. Each multiplication is timed individually, and the whole loop is timed as well. Reported: total time, mean/std/min per iteration, GFLOPS (`2·N³ / time`), peak GPU memory.

**Workload B: neural network training.** MLP `128 → 256 → ReLU → 256 → ReLU → 2`, trained on a synthetic binary-classification dataset (20,000 samples, 128 features, seed 42) with Adam (lr 1e-3), CrossEntropyLoss, batch size 512, 5 epochs. The dataset is generated on the CPU with a seeded generator, so both machines use the same data; the model's initial weights and the shuffling order are also seeded. The whole dataset is moved to the device once (transfer time is recorded separately) and batches are sliced on the device, so the test measures compute, not data-loading. Training is repeated 3 times (fresh model each time) after an untimed warm-up, and the mean is reported to reduce noise.

**Timing.** `time.perf_counter()` is used, with `torch.cuda.synchronize()` before and after every timed section on GPU (CUDA calls are asynchronous; without this the numbers would be wrong). TF32 is disabled so both devices use strict float32 arithmetic.

**Metrics sampled** in a background thread every 0.25 s during each workload: system-wide CPU utilization, process RAM (RSS), and GPU utilization via `nvidia-smi` (GPU runs only).

## 3. Run the local CPU notebook

1. Python 3.9+ with Jupyter or VS Code. The first cell installs missing packages (`torch`, `numpy`, `psutil`).
2. Plug in the charger, close heavy programs, disable battery-saver mode.
3. Open `local_cpu_benchmark.ipynb`, optionally fill in `LOCAL_POWER_WATTS` and `ELECTRICITY_TARIFF_PER_KWH` (section 4), and **Run All**.
4. Output: `results/local_cpu_results.json`.

The GPU (MX250) is hidden from PyTorch with `CUDA_VISIBLE_DEVICES=""` before `torch` is imported, so the CPU is guaranteed to be the device used. If you ran a cell that imported torch earlier, restart the kernel first.

## 4. Run the Colab GPU notebook

1. Upload `google_colab_gpu_benchmark.ipynb` to https://colab.research.google.com.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The last cell downloads `colab_gpu_results.json`.
4. Save it as `results/colab_gpu_results.json`.

If no GPU is allocated, the notebook says so and falls back to CPU. The JSON is then flagged `device_used: "cpu"` and the comparison notebook warns that it is not GPU data. The Colab free tier may give a different GPU model than a T4; the actual model is recorded.

## 5. Compare

Put both JSON files in `results/` and run `comparison.ipynb` (needs only numpy, pandas, matplotlib). It validates schema and configuration, prints warnings (CPU fallback, differing PyTorch versions, dataset checksum mismatch), and produces:

- a summary table (`results/summary_table.csv` / `.md`),
- a cost table,
- charts in `results/` (`chart_performance.png`, `chart_speedup_memory_loss.png`, `chart_timing_detail.png`).

## 6. Metrics explained

| Metric | Meaning |
|---|---|
| Matmul total time | Wall-clock time of the 10 timed multiplications |
| GFLOPS | Billions of floating-point operations per second, `2N³/mean iteration time` |
| NN training time | Mean wall-clock time of one full 5-epoch training (3 runs averaged) |
| Throughput | `samples × epochs / training time` (samples per second) |
| Total processing time | Whole benchmark including data generation and warm-ups |
| Speed-up | `CPU time / GPU time` (for throughput: `GPU / CPU`). 1x means equal; below 1x means the GPU was slower |
| Peak VRAM | `torch.cuda.max_memory_allocated`: memory PyTorch tensors used (excludes the CUDA context overhead that `nvidia-smi` also shows) |
| Process RAM peak | Highest resident memory of the Python process (includes the PyTorch runtime) |
| CPU / GPU utilization | Mean of sampled values; GPU value comes from `nvidia-smi` |
| Final loss | Mean training loss of the last epoch (should match closely on both devices) |

Metrics that cannot be measured (for example VRAM on the CPU run) are stored as `null` and shown as `N/A`, never as zero. Each JSON lists them under `unavailable_metrics`.

## 7. Cost analysis

Costs are per benchmark run and based on `total_processing_time_s`. Three categories are kept separate:

- **Actual charge**: Colab free tier is recorded as 0.0 (free usage). On a paid Colab plan the notebook cannot see your charges, so it stores `null`; check your Colab billing. Local electricity is not metered per run (`null`).
- **Estimated cost**: computed only if you provide the inputs: `LOCAL_POWER_WATTS` + `ELECTRICITY_TARIFF_PER_KWH` locally, and `COLAB_GPU_HOURLY_PRICE` on Colab. Otherwise `null`. Nothing is assumed on your behalf. For laptop power, use a wall power meter if possible; if you use the CPU's rated TDP instead, say so in your report since it is only a rough upper-level figure. For Colab, derive the hourly price from your plan (compute units consumed per hour × price per unit) or from a cloud-GPU price you document.
- **Free usage**: flagged with `usage_type: "free"`.

## 8. Limitations and reproducibility

- **GPU speed-up depends heavily on workload size.** The suggested neural network is tiny; a GPU may show only a modest speed-up (or none) because kernel-launch and Python overhead dominate. Matrix multiplication shows the hardware gap more clearly. To demonstrate larger gains, increase `hidden_sizes`, `n_samples` or `batch_size`, **identically in both notebooks**.
- Laptop results vary with thermal throttling, power mode, background processes and BLAS threading. Colab results vary with the GPU assigned, host CPU and neighbouring load. Repeat each notebook a few times and keep the runs you report.
- Colab's free CPU has very few cores, so the Colab CPU figures are not equal to your laptop's.
- Different PyTorch versions can produce different random streams or kernels; versions are recorded and a mismatch triggers a warning.
- GPU utilization is sampled coarsely (0.25 s) through `nvidia-smi` and is only indicative; very short workloads yield few samples.
- Only float32 is benchmarked (no mixed precision), so tensor-core advantages are deliberately not exploited.
- Costs cover the benchmark duration only, not Colab start-up or idle time.
- The laptop's MX250 is intentionally not used. A third result (`local_mx250`) could be added later by running the same workload with CUDA enabled.
