# A7 inference profile: cold/warm and cost groups

Benchmark command used the original repo adapter with `PYTHONDONTWRITEBYTECODE=1`. One 70-service source fixture was used (not 32 as originally planned); same doc schema, real frozen models. Each method: one cold call, 30 warm calls, then cProfile around ten additional warm calls. Machine: Windows 11, Python 3.13.5, Intel Core i7-9750H, 12 logical CPUs. RSS from `psutil.Process().memory_info().rss`.

| Method | Cold wall ms | RSS before→after cold MB | Warm median ms | Warm p95 ms | RSS after warm MB | Profiled 10-call cumulative share: hash / checkpoint load / predict-forward-Torch / other |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 11,975.9 | 56.3→470.8 | 87.7 | 102.1 | 471.3 | 0.15% / 50.35% / 29.35% / 20.15% |
| Dense | 218.1 | 470.8→474.9 | 198.3 | 211.9 | 476.4 | 0.12% / 62.62% / 20.04% / 17.23% |

Profile output for both methods, including top 25 functions by cumulative time, is `bench/a7_profile.txt`. The cold P1 call includes first-time import/engine setup; cold Dense follows the already-warmed P1 process and is not a process-cold measurement. `checked()` hashing itself is a negligible share. Repeated checkpoint deserialization dominates this adapter call path. Warm inference on this 70-service fixture is below the historical 0.1 s P1 / 0.2 s Dense approximations for P1 and close to 0.2 s for Dense; therefore the Dense figure is reproducible on this machine/configuration, and P1 ~0.1 s is also plausible. Cross-run historical measurement provenance was not found, so exact reproduction of the thesis measurement procedure cannot be claimed. Do not generalize these values across hardware or cold startup.

Vietnamese thesis text: “Trên máy thử nghiệm (Windows 11, Python 3.13.5, Core i7-9750H, 12 luồng logic), thời gian suy luận ấm trên fixture 70 dịch vụ đạt trung vị 87,7 ms (P95 102,1 ms) với P1 và 198,3 ms (P95 211,9 ms) với P3-Dense. Lần gọi lạnh P1 mất 11,98 s do bao gồm khởi tạo tiến trình/thư viện; Dense gọi sau đó mất 218,1 ms. Profiling cho thấy việc nạp checkpoint chiếm khoảng 50,35% thời gian P1 và 62,62% Dense, trong khi xác minh SHA-256 chiếm dưới 0,2%. Vì vậy các số xấp xỉ 0,1 s và 0,2 s chỉ phù hợp với suy luận ấm trên cấu hình thử nghiệm này, không phản ánh thời gian khởi động lạnh.”
