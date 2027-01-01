import math
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from queue import Empty
from pathlib import Path
import multiprocessing as mp
import logging
import sys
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
    parser.add_argument("--t-final", type=float, default=2.0, help="Heat simulation duration in minutes.")

    parser.add_argument("--particle-count", type=int, help="Particles (MC 16,777,216; DCS 16,384).")
    parser.add_argument("--domain", type=float, default=1.0, help="MC domain.")
    parser.add_argument("--sigma-t", type=float, default=1.0, help="MC total cross section.")
    parser.add_argument("--p-scatter", type=float, default=0.8, help="MC scattering probability.")

    args = parser.parse_args(argv)
    if args.particle_count is None:
        args.particle_count = 2**24 if args.workload == "mc" else 2**14
    for flag, value, low, high in (
        ("--seed", args.seed, 0, 2**64 - 1),
        ("--N", args.N, 1, 2**31 - 1),
        ("--maxiter", args.maxiter, 1, 2**32 - 1),
        ("--particle-count", args.particle_count, 1, 2**32 - 1),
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
    if args.grid_size is not None and args.grid_size > 2**32 - 1:
        parser.error("--grid-size must be at most 4,294,967,295")
        
    return args

def framework_implementation(args):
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
    return workload_map[args.workload]

def workload(queue, args, kernel_start_event):
    try:
        implementation = framework_implementation(args)
        runtime, result = implementation(args, kernel_start_event)
        queue.put({
            "type": "workload",
            "runtime_ms": runtime,
            "particle_count": args.particle_count,
            "result": result
        })
    except Exception as e:
        queue.put({
            "type": "error",
            "message": f"An error occurred: {e}"
        })
        raise

def monitor(queue, stop_event, ready_event, kernel_start_event):
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            _monitor_gpu(pynvml, queue, stop_event, ready_event, kernel_start_event)
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        logging.exception("GPU monitor failed")
        queue.put({"type": "error", "message": str(exc)})
        raise

def _monitor_gpu(pynvml, queue, stop_event, ready_event, kernel_start_event):
    from cupy.cuda import runtime
    handle = pynvml.nvmlDeviceGetHandleByPciBusId(runtime.deviceGetPCIBusId(0))
    queue.put({
        "type"    : "gpu_stats",
        "name"    : pynvml.nvmlDeviceGetName(handle),
        "driver"  : pynvml.nvmlSystemGetDriverVersion(),
    })

    gpu_samples = []
    mem_util_samples = []
    power_samples = []

    # Warm-up run
    pynvml.nvmlDeviceGetUtilizationRates(handle)
    pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlDeviceGetPowerUsage(handle)
    ready_event.set()

    # Wait for kernel to start, then start monitoring
    while not kernel_start_event.is_set():
        if stop_event.is_set():
            queue.put({"type": "gpu_summary", "num_samples": 0})
            return

        kernel_start_event.wait(timeout=MONITOR_INTERVAL)

    # Gather information
    try:
        while not stop_event.is_set():
            if not kernel_start_event.is_set(): # If benchmark is finished
                stop_event.wait()
                break

            util     = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem      = pynvml.nvmlDeviceGetMemoryInfo(handle)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)

            # Do not save sample if benchmark is finished
            if not kernel_start_event.is_set(): continue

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
        if not gpu_samples:
            queue.put({"type": "gpu_summary", "num_samples": 0})
        else:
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

def _print_gpu(message):
    gpu = message["gpu"]
    mem_used = message["mem_used"]
    mem_total = message["mem_total"]

    mem_used_gb = mem_used / (1024 ** 3)
    mem_total_gb = mem_total / (1024 ** 3)
    mem_percent = mem_used/mem_total * 100
    print(
        f"\rGPU: {gpu:3.1f}% | "
        f"VRAM: {mem_used_gb:.2f}/{mem_total_gb:.2f} GB "
        f"({mem_percent:.1f}%)",
        end="",
        flush=True
    )

def _print_summary(message):
    logging.info("GPU Summary (%d samples)", message["num_samples"])
    if not message["num_samples"]: return

    logging.info("")
    logging.info(f"Max GPU Utilization     :    {message['gpu_max']:>3.2f}%")
    logging.info(f"Avg GPU Utilization     :    {message['gpu_avg']:>3.2f}%")
    logging.info(f"Max Memory Utilization  :    {message['mem_util_max']:>3.2f}%")
    logging.info(f"Avg Memory Utilization  :    {message['mem_util_avg']:>3.2f}%")
    logging.info(f"Max Power               :    {message['power_max']:>3.2f} W")
    logging.info(f"Avg Power               :    {message['power_avg']:>3.2f} W")

def _print_workload(message):
    print("\r" + " " * 100 + "\r", end="")
    logging.info("")

    runtime = message["runtime_ms"]
    if not math.isfinite(runtime) or runtime < 0:
        raise ValueError("Invalid GPU runtime")
    logging.info("  * Runtime: %.17g ms", runtime)

    result = message["result"]
    if isinstance(result, tuple): # Monte Carlo
        transmitted, reflected, absorbed, steps = result
        n = message["particle_count"]
        if transmitted + reflected + absorbed != n or steps < n:
            raise ValueError("Invalid slab tallies")
        logging.info(f"transmitted={transmitted} reflected={reflected} absorbed={absorbed} steps={steps}")
        logging.info(f"Result (transmission probability): {transmitted / n:.17g}")
    else:
        if not math.isfinite(result):
            raise ValueError("Non-finite result")
        logging.info("  * Result: %.17g", result)
    logging.info("")

def cleanup_process(process):
    if process.pid is None: return
    process.join(timeout=2)
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()

def receive_message(queue):
    try:
        message = queue.get(timeout=0.1)
    except Empty:
        return None

    # Handle message
    match message["type"]:
        case "gpu_stats":
            logging.info(f"GPU name        : {message['name']}")
            logging.info(f"Driver version  : {message['driver']}")
        case "gpu":
            _print_gpu(message)
        case "workload":
            _print_workload(message)
        case "gpu_summary":
            _print_summary(message)
        case "error":
            logging.error(message["message"])

    return message["type"]


if __name__ == "__main__":
    args = parse_args()
    mp.set_start_method("spawn")

    logging.info("")
    logging.info("#"*40)
    logging.info(f"Framework       : {FRAMEWORKS[args.framework]}")
    logging.info(f"Workload        : {NUM_METHOD[args.workload]}\n")

    logging.info("Parameters: %s", vars(args))

    queue = mp.Queue()
    stop_event = mp.Event()
    ready_event = mp.Event()
    kernel_start_event = mp.Event()

    monitor_process = mp.Process(target=monitor, args=(queue, stop_event, ready_event, kernel_start_event))
    workload_process = mp.Process(target=workload, args=(queue, args, kernel_start_event))

    try:
        monitor_process.start()
        deadline = time.monotonic() + 30
        while not ready_event.wait(timeout=0.1):
            if not monitor_process.is_alive() or time.monotonic() >= deadline:
                sys.exit("GPU monitor failed to initialize")

        workload_process.start()
        logging.info(f"Workload PID    : {workload_process.pid}")

        received_workload = False
        while workload_process.is_alive():
            if not monitor_process.is_alive():
                sys.exit("GPU monitor exited during execution")
            if receive_message(queue) == "workload":
                received_workload = True

        stop_event.set()
        deadline = time.monotonic() + 30
        while True:
            monitor_alive = monitor_process.is_alive()
            if monitor_alive and time.monotonic() >= deadline:
                sys.exit("GPU monitor failed to stop")

            # Fetch last message
            msg_type = receive_message(queue)
            if msg_type == "workload":
                received_workload = True
            if msg_type is None and not monitor_alive:
                break

        if workload_process.exitcode:
            sys.exit("Workload execution failed")
        if monitor_process.exitcode:
            sys.exit("GPU monitoring failed")
        if not received_workload:
            sys.exit("No workload result received")
    finally:
        stop_event.set()
        cleanup_process(workload_process)
        cleanup_process(monitor_process)
        queue.close()
        queue.join_thread()
