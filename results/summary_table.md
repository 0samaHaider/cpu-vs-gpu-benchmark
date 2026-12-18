| Metric                                 | Local CPU (Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz)   | Colab GPU (Tesla T4)   |
|:---------------------------------------|:--------------------------------------------------------|:-----------------------|
| Matrix multiplication, total time (s)  | 10.973                                                  | 0.394                  |
| Matrix multiplication, GFLOPS          | 125.3                                                   | 3,494.3                |
| Neural network training, mean time (s) | 1.098                                                   | 0.416                  |
| Throughput (samples/s)                 | 91,046                                                  | 240,153                |
| Total processing time (s)              | 20.478                                                  | 9.034                  |
| Final training loss                    | 0.2718                                                  | 0.2718                 |
| Final training accuracy                | 0.8986                                                  | 0.8989                 |
| Peak VRAM, matmul (MB)                 | N/A                                                     | 264.1                  |
| Peak VRAM, NN training (MB)            | N/A                                                     | 66.9                   |
| Total VRAM (GB)                        | N/A                                                     | 14.56                  |
| Process RAM peak, NN training (MB)     | 375                                                     | 1,208                  |
| System RAM total (GB)                  | 31.78                                                   | 12.67                  |
| CPU utilization, NN training (%)       | 68.8                                                    | 97.8                   |
| GPU utilization, NN training (%)       | N/A                                                     | 35.8                   |
| GPU utilization, matmul (%)            | N/A                                                     | 99.0                   |
| Speed-up, matrix multiplication        | 1x baseline                                             | 27.85x                 |
| Speed-up, NN training                  | 1x baseline                                             | 2.64x                  |
| Speed-up, throughput                   | 1x baseline                                             | 2.64x                  |
| Speed-up, total processing time        | 1x baseline                                             | 2.27x                  |