import math
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from queue import Empty
from pathlib import Path
import multiprocessing as mp
import pynvml
import logging
import sys
import traceback
import time

LOG_FILE = Path(__file__).resolve().parent / "PySolver.log"
MONITOR_INTERVAL = 0.01

FRAMEWORKS = {
    "cupy"  : "CuPy",
    "numba" : "Numba"
}

NUM_METHOD = {
    "mc"        : "Monte Carlo",
    "cg"        : "Conjugate Gradient",
    "dcs"       : "Direct Coulomb Summation",
    "spectral"  : "Spectral",
    "spmv"      : "Sparse Matrix-Vector Multiplication",
    "stencil"   : "Stencil",
}

logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("numba_cuda").setLevel(logging.WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    ]
)

def parse_args(argv=None):
    parser = ArgumentParser(
        description="Run a GPU workload.",
        formatter_class=ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--framework", choices=FRAMEWORKS, required=True)
    parser.add_argument("--workload", choices=NUM_METHOD, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Unsigned 64-bit Philox seed.")

    parser.add_argument("--N", type=int, default=100, help="CG problem size.")
    parser.add_argument("--maxiter", type=int, default=5_000, help="CG iteration limit.")
    parser.add_argument("--tol", type=float, default=1e-10, help="CG relative tolerance.")

    parser.add_argument("--grid-size", type=int, help="Points per axis for DCS or heat.")
    parser.add_argument("--t-final", type=float, default=5.0, help="Heat simulation duration in minutes.")

    parser.add_argument("--particle-count", type=int, default=5_000, help="Number of particles for MC or DCS.")
    parser.add_argument("--domain", type=float, default=1.0, help="MC domain.")
    parser.add_argument("--sigma-t", type=float, default=1.0, help="MC total cross section.")
    parser.add_argument("--p-scatter", type=float, default=0.8, help="MC scattering probability.")

    args = parser.parse_args(argv)
    for flag, value, low, high in (
        ("--seed", args.seed, 0, 2**64 - 1),
        ("--particle-count", args.particle_count, 1, 2**32 - 1),
        ("--N", args.N, 1, 2**31 - 1),
        ("--maxiter", args.maxiter, 1, 2**32 - 1),
    ):
        if not low <= value <= high:
            parser.error(f"{flag} must be between {low} and {high}")

    for flag, value in (("--tol", args.tol), ("--t-final", args.t_final),
                        ("--domain", args.domain), ("--sigma-t", args.sigma_t)):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{flag} must be finite and positive")

    if not 0 <= args.p_scatter <= 1:
        parser.error("--p-scatter must be between 0 and 1")
    if args.workload in ("dcs", "stencil", "spmv", "spectral") and (args.grid_size is None or args.grid_size < 2):
        parser.error("--grid-size must be at least 2")
        
    return args

def monitor(queue, stop_event, ready_event, kernel_start_event):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    queue.put({
        "type"    : "gpu_stats",
        "name"    : pynvml.nvmlDeviceGetName(handle),
        "driver"  : pynvml.nvmlSystemGetDriverVersion(),
    })

    gpu_samples = []
    mem_util_samples = []
    power_samples = []

    # Warm-up run
    _ = pynvml.nvmlDeviceGetUtilizationRates(handle)
    ready_event.set()

    # Wait for kernel to start, then start monitoring
    while not kernel_start_event.is_set():
        if stop_event.is_set():
            pynvml.nvmlShutdown()
            return

        kernel_start_event.wait(timeout=0.1)

    # Gather information
    try:
        while not stop_event.is_set():
            util     = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem      = pynvml.nvmlDeviceGetMemoryInfo(handle)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)

            gpu_samples.append(util.gpu)
            mem_util_samples.append(util.memory)
            power_samples.append(power_mw / 1000)
            
            queue.put({
                "type"       : "gpu",
                "gpu"        : util.gpu,
                "mem_used"   : mem.used,
                "mem_total"  : mem.total
            })

            time.sleep(MONITOR_INTERVAL)
    finally:
        if gpu_samples:
            queue.put({
                "type"          : "gpu_summary",
                "gpu_max"       : max(gpu_samples),
                "gpu_avg"       : sum(gpu_samples) / len(gpu_samples),
                "mem_util_max"  : max(mem_util_samples),
                "mem_util_avg"  : sum(mem_util_samples) / len(mem_util_samples),
                "power_max"     : max(power_samples),
                "power_avg"     : sum(power_samples) / len(power_samples),
                "num_samples"   : len(gpu_samples),
            })
        pynvml.nvmlShutdown()

def workload(queue, args, kernel_start_event):
    if args.framework == "cupy":
        from cupy_methods import (
            cupy_monte_carlo, cupy_conjugate_gradient, cupy_dcs,
            cupy_spectral, cupy_spmv, cupy_stencil
        )

        workload_map = {
            "mc"        : cupy_monte_carlo,
            "cg"        : cupy_conjugate_gradient,
            "dcs"       : cupy_dcs,
            "spectral"  : cupy_spectral,
            "spmv"      : cupy_spmv,
            "stencil"   : cupy_stencil,
        }
    else:
        from numba_methods import (
            numba_monte_carlo, numba_conjugate_gradient, numba_dcs,
            numba_spectral, numba_spmv, numba_stencil
        )

        workload_map = {
            "mc"        : numba_monte_carlo,
            "cg"        : numba_conjugate_gradient,
            "dcs"       : numba_dcs,
            "spectral"  : numba_spectral,
            "spmv"      : numba_spmv,
            "stencil"   : numba_stencil,
        }

    implementation = workload_map[args.workload]
    try:
        runtime, result = implementation(args, kernel_start_event)

        queue.put({
            "type": "workload",
            "runtime_ms": runtime,
            "result": result
        })
    except Exception as e:
        logging.error(f"An error occured: {e}")
        traceback.print_exc()
        
        queue.put({
            "type": "error",
            "message": "An error occured"
        })
        raise

def _print_workload(message):
    print("\r" + " " * 100 + "\r", end="")
    logging.info("")
    logging.info("GPU Summary:")
    logging.info(f"  * Runtime  :    {message['runtime_ms']:,.3f} ms")
    logging.info(f"  * Result   :    {message['result']}")
    logging.info("")

def _print_gpu(message):
    gpu = message["gpu"]
    mem_used = message["mem_used"]
    mem_total = message["mem_total"]

    mem_used_gb = mem_used / (1024 ** 3)
    mem_total_gb = mem_total / (1024 ** 3)
    mem_percent = mem_used / mem_total * 100

    print(
        f"\rGPU: {gpu:3.1f}% | "
        f"VRAM: {mem_used_gb:.2f}/{mem_total_gb:.2f} GB "
        f"({mem_percent:.1f}%)",
        end="",
        flush=True
    )


if __name__ == "__main__":
    args = parse_args()
    mp.set_start_method("spawn")

    logging.info("")
    logging.info("#"*40)
    logging.info(f"Framework       : {FRAMEWORKS[args.framework]}")
    logging.info(f"Workload        : {NUM_METHOD[args.workload]}\n")

    queue = mp.Queue()
    stop_event = mp.Event()
    ready_event = mp.Event()
    kernel_start_event = mp.Event()

    monitor_process = mp.Process(target=monitor, args=(queue, stop_event, ready_event, kernel_start_event))
    workload_process = mp.Process(target=workload, args=(queue, args, kernel_start_event))

    monitor_process.start()
    ready_event.wait()
    workload_process.start()

    logging.info(f"Exec Arguments  : {sys.argv}")
    logging.info(f"Workload PID    : {workload_process.pid}")
    logging.info(f"Parent PID      : {mp.current_process().pid}")
    logging.info(f"Process         : {mp.current_process().name}")

    gpu = 0
    mem_used = 0
    mem_total = 0

    while workload_process.is_alive():
        try:
            message = queue.get(timeout=0.1)
        except Empty:
            message = None

        while message is not None:
            if message["type"] == "gpu_stats":
                logging.info(f"GPU name        : {message['name']}")
                logging.info(f"Driver version  : {message['driver']}")
            
            elif message["type"] == "gpu":
                _print_gpu(message)

            elif message["type"] == "workload":
                _print_workload(message)

            try:
                message = queue.get_nowait()
            except Empty:
                message = None

    # Fetch last message
    while True:
        try:
            message = queue.get_nowait()
        except Empty:
            break

        if message["type"] == "workload":
            _print_workload(message)

    stop_event.set()

    workload_process.join()
    monitor_process.join(timeout=30)

    if workload_process.exitcode:
        sys.exit(1)

    # Fetch summary
    while True:
        try:
            message = queue.get_nowait()
        except Empty:
            break

        if message["type"] == "gpu_summary":
            logging.info("")
            logging.info(f"Max GPU Utilization     :    {message['gpu_max']:>3.2f}%")
            logging.info(f"Avg GPU Utilization     :    {message['gpu_avg']:>3.2f}%")
            logging.info(f"Max Memory Utilization  :    {message['mem_util_max']:>3.2f}%")
            logging.info(f"Avg Memory Utilization  :    {message['mem_util_avg']:>3.2f}%")
            logging.info(f"Max Power               :    {message['power_max']:>3.2f} W")
            logging.info(f"Avg Power               :    {message['power_avg']:>3.2f} W")
            logging.info(f"Number of Samples       :    {message['num_samples']}")

