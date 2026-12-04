"""Record resource use while running an existing Python training script."""

import argparse
import json
import os
import runpy
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


class CudaMemory:
    """Track allocator peaks and a sampled whole-device memory peak."""

    def __init__(self, device):
        import torch

        self.cuda = torch.cuda
        self.device = torch.device(device)
        properties = self.cuda.get_device_properties(self.device)
        self.name = properties.name
        self.total_bytes = properties.total_memory
        self.cuda.reset_peak_memory_stats(self.device)
        self.sampled_peak_bytes = None
        self.sample_error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        while True:
            try:
                free, total = self.cuda.mem_get_info(self.device)
            except RuntimeError as error:
                self.sample_error = str(error)
                return
            used = total - free
            if self.sampled_peak_bytes is None or used > self.sampled_peak_bytes:
                self.sampled_peak_bytes = used
            if self.stop.wait(1):
                return

    def finish(self):
        self.stop.set()
        self.thread.join()
        allocated = self.cuda.max_memory_allocated(self.device)
        reserved = self.cuda.max_memory_reserved(self.device)
        return {
            "name": self.name,
            "device": str(self.device),
            "capacity_bytes": self.total_bytes,
            "peak_pytorch_allocated_bytes": allocated,
            "peak_pytorch_reserved_bytes": reserved,
            "peak_pytorch_allocated_pct": 100 * allocated / self.total_bytes,
            "peak_pytorch_reserved_pct": 100 * reserved / self.total_bytes,
            "sampled_device_used_peak_bytes": self.sampled_peak_bytes,
            "sampled_device_used_peak_pct": (
                100 * self.sampled_peak_bytes / self.total_bytes
                if self.sampled_peak_bytes is not None else None
            ),
            "sampling_interval_seconds": 1,
            "sampling_error": self.sample_error,
        }


def peak_process_rss_bytes():
    if not sys.platform.startswith(("linux", "darwin")):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * 1024 if sys.platform.startswith("linux") else peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="Device used by the trainer, such as cuda:0 or cpu.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Python trainer and its arguments, after --.")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not Path(command[0]).is_file():
        parser.error("provide the path to a Python trainer after --")
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        parser.error("--device must be cpu or an explicit CUDA device such as cuda:0")

    trainer = Path(command[0]).resolve()
    working_directory = os.getcwd()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        cpu_start = os.times()
        memory = None
        status = "completed"
        error_name = None
        try:
            if args.device != "cpu":
                memory = CudaMemory(args.device)
            sys.argv = [str(trainer), *command[1:]]
            sys.path.insert(0, str(trainer.parent))
            runpy.run_path(str(trainer), run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                status, error_name = "failed", "SystemExit"
            raise
        except BaseException as error:
            status, error_name = "failed", type(error).__name__
            raise
        finally:
            wall_seconds = time.perf_counter() - started
            cpu_end = os.times()
            self_cpu = cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
            child_cpu = (
                cpu_end.children_user + cpu_end.children_system
                - cpu_start.children_user - cpu_start.children_system
            )
            gpu = None
            gpu_error = None
            if memory is not None:
                try:
                    gpu = memory.finish()
                except RuntimeError as error:
                    gpu_error = str(error)
            json.dump({
                "status": status,
                "error": error_name,
                "command": command,
                "working_directory": working_directory,
                "requested_device": args.device,
                "started_at_utc": started_at,
                "wall_seconds": wall_seconds,
                "cuda_job_wall_hours": wall_seconds / 3600 if memory is not None else None,
                "process_cpu_seconds": self_cpu,
                "reaped_child_cpu_seconds": child_cpu,
                "cpu_core_hours": (self_cpu + child_cpu) / 3600,
                "peak_process_rss_bytes": peak_process_rss_bytes(),
                "gpu": gpu,
                "gpu_measurement_error": gpu_error,
            }, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
