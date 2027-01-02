## Benchmark architecture

```text
benchmark.sh                         Select framework, workload and problem size
└── py/benchmark.py
    └── main()                       Create the output directory and metadata
        └── benchmark()
            ├── Repeat 5 times
            │   ├── measure()        Launch a fresh solver and capture run-N.log
            │   │   └── Solver       Report GPU runtime, result and GPU metrics
            │   └── record()         Append the run or failure to runs.jsonl
            ├── summarize()          Aggregate the five successful runs
            │   └── statistics_for() Compute statistics for each metric
            └── record()             Write summary.jsonl
```



## Solver architecture



```text
Solver entry point
├── parse_args()                     Validate inputs and apply defaults
├── Start GPU monitor                Initialize NVML and signal readiness
│   └── monitor_gpu()                Wait for the timed computation
│       └── Sample every 10 ms       Collect utilization and power, display VRAM
├── workload()
│   ├── framework_implementation()   Select the numerical method
│   └── implementation()
│       ├── Initialize and warm up
│       ├── Time computation         Signal the monitor to start and stop sampling
│       └── Return runtime and result
├── Stop monitor                     Collect the GPU summary
├── print_workload()                 Report runtime and numerical result
└── print_summary()                  Report sample count, utilization and power
```



## Build notes

On Linux x86_64 with Python 3.10–3.13, CMake 3.20+ and an NVIDIA A100, run

```bash
bash install.sh
bash cpp/compile.sh
bash benchmark.sh
```

The scripts activate `thesis-sycl` automatically. Set `SPACK_ROOT` or `JULIA_BIN` to reuse custom installation paths.
