# DepthCore Benchmark Report

| Model | Device | Precision | Resolution | Load (ms) | P50 (ms) | P95 (ms) | IPS | Peak RAM (MB) | Peak VRAM (MB) | PointCloud (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| depth-anything-v2-small | cpu | fp32 | 256 | 557.5 | 241.8 | 251.9 | 4.11 | 2053.8 | 0.0 | 54.7 |
| depth-anything-v2-small | cpu | fp32 | 384 | 557.5 | 482.4 | 491.3 | 2.08 | 2142.9 | 0.0 | 49.6 |
| depth-anything-v2-small | cpu | fp32 | 518 | 557.5 | 1004.2 | 1024.6 | 1.00 | 2255.0 | 0.0 | 53.7 |
| depth-anything-v2-small | cuda:0 | fp32 | 256 | 671.3 | 100.7 | 202.2 | 8.00 | 2250.7 | 152.8 | 51.3 |
| depth-anything-v2-small | cuda:0 | fp32 | 384 | 671.3 | 105.8 | 111.1 | 9.45 | 2251.3 | 210.6 | 53.1 |
| depth-anything-v2-small | cuda:0 | fp32 | 518 | 671.3 | 130.0 | 132.4 | 7.69 | 2252.7 | 302.9 | 49.6 |
| depth-anything-v2-small | cuda:0 | fp16 | 256 | 477.1 | 110.8 | 116.7 | 9.22 | 2364.5 | 159.6 | 52.9 |
| depth-anything-v2-small | cuda:0 | fp16 | 384 | 477.1 | 109.5 | 112.1 | 9.22 | 2413.1 | 225.6 | 54.2 |
| depth-anything-v2-small | cuda:0 | fp16 | 518 | 477.1 | 124.2 | 127.5 | 8.15 | 2429.8 | 331.9 | 56.8 |
| midas-dpt-swinv2-tiny | cpu | fp32 | 256 | 563.8 | 359.2 | 363.7 | 2.81 | 2322.2 | 0.0 | 50.1 |
| midas-dpt-swinv2-tiny | cuda:0 | fp32 | 256 | 717.6 | 121.3 | 128.2 | 8.50 | 2172.8 | 270.3 | 46.8 |
| midas-dpt-swinv2-tiny | cuda:0 | fp16 | 256 | 633.1 | 135.7 | 136.2 | 7.45 | 2205.5 | 240.6 | 49.3 |
