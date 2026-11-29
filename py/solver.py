from argparse import ArgumentParser
from queue import Empty
from datetime import datetime
from pathlib import Path
import multiprocessing as mp
import pynvml
import logging
import sys
import traceback
import time
from exceptions import StabilityException, ConvergenceException

#!ISSUE: validation obfuscates results; samples are procuring during validation.
#! This means that there are empty values at the end of the stopwatch.
LOG_FILE = Path(__file__).resolve().parent / "solver.log"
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

def parse_args():
    parser = ArgumentParser(
        description="Run the multi-framework GPU solver.",
    )

    parser.add_argument(
        "--framework",
        choices=["cupy", "numba"],
        required=True,
        help="Computational framework to use.",
    )

    parser.add_argument(
        "--workload",
        choices=["mc", "cg", "dcs", "spectral", "spmv", "stencil"],
        required=True,
        help="Numerical method to calculate: " \
            "Monte Carlo, Conjugate Gradient, Direct Coulomb Simulation, " \
            "Spectral, Sparse Matrix Vector, Stencil.",
    )

    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run a CPU reference calculation and compare the result. BROKEN",
    )

    ### Workload specific arguments

    # Monte Carlo
    parser.add_argument(
        "--N",
        type=int,
        default=50_000,
        help="Problem size N for the Monte Carlo integration. Default is 100.",
    )

    parser.add_argument(
        "--d",
        type=int,
        default=50,
        help="Dimension d for the Monte Carlo integration. Default is 10.",
    )

    parser.add_argument(
        "--bound",
        type=float,
        default=6.0,
        help="Domain bound used for volume for Monte Carlo. Default value is 6.0, " \
            "accurate enough for double-point floating values.",
    )

    # Conjugate Gradient
    parser.add_argument(
        "--maxiter",
        type=int,
        default=5_000,
        help="Maximum number of iterations for the Conjugate Gradient. " \
            "Default is 1000.",
    )

    parser.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="Convergence tolerance for the Conjugate Gradient. Default is 1e-10.",
    )

    # DCS
    parser.add_argument(
        "--particle-count",
        type=int,
        default=5_000,
        help="Amount of particles for the DCS. Default is 100."
    )

    # Heat Equation
    parser.add_argument(
        "--grid-size",
        type=int,
        help="Number of grid points along each spatial dimension needed to solve the Heat Equation.",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=200,
        help="Amount of iterations for Sparse Matrix-Vector Multiplication. " \
            "Default is 200.",
    )

    parser.add_argument(
        "--t-final",
        type=float,
        default=5,
        help="The duration for the simulation in minutes. Default is 5 minutes."
    )

    args = parser.parse_args()

    if args.workload in ("dcs", "spectral", "stencil"):
        if args.grid_size is None or args.grid_size <= 0:
            parser.error("Grid size must be a positive integer")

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

        if args.validate:
            from numpy_methods import (
                numpy_theoretical_mc, numpy_cg, numpy_dcs,
                numpy_spectral, numpy_spmv, numpy_stencil
            )

            numpy_workload_map = {
                "mc": numpy_theoretical_mc,
                "cg": numpy_cg,
                "spectral": numpy_spectral
            }

            expected = numpy_workload_map[args.workload](args)

            queue.put({
                "type": "validate",
                "cpu_result": expected,
                "gpu_result": result,
            })

        queue.put({
            "type": "workload",
            "runtime_ms": runtime,
            "result": result
        })
    except Exception as e: #! Treba dodati u __main__ zaseban check ako se desi neki error
        print(f"An unknown error occured: {e}")
        traceback.print_exc()
        
        queue.put({
            "type": "error",
            "message": "An unknown error occured"
        })

def print_workload_(message):
    print("\r" + " " * 100 + "\r", end="")
    logging.info("")
    logging.info("GPU Summary:")
    logging.info(f"  * Runtime  :    {message['runtime_ms']:,.3f} ms")
    logging.info(f"  * Result   :    {message['result']:,.3f}")
    logging.info("")

def print_gpu_(message):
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

def print_validate_(message): #! ovo treba staviti u logging
    cpu_result = message['cpu_result']
    gpu_result = message['gpu_result']
    difference = abs(cpu_result - gpu_result)
    
    print("\n\nResult Validity:")
    print(f" - CPU result  :  {cpu_result:2.3f}")
    print(f" - GPU result  :  {gpu_result:2.3f}")
    print(f" - Difference  :  {difference:2.3f}")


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

    logging.info(f"Timestamp       : {datetime.now()}")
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
            
            elif message["type"] == "validate":
                print_validate_(message)

            elif message["type"] == "gpu":
                print_gpu_(message)

            elif message["type"] == "workload":
                print_workload_(message)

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
            print_workload_(message)

    stop_event.set()

    workload_process.join()
    monitor_process.join(timeout=30)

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

