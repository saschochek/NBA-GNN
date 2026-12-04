"""Run a training script and record its cost in ./resources.json.

Usage: python measure_run.py <script.py> [script args...]
Records wall time, peak CPU memory (max RSS), peak GPU memory (if CUDA is
used), device name and library versions, for the cost section of the report.
"""
import json
import platform
import runpy
import sys
import time
from pathlib import Path


def peak_rss_mb():
    try:
        import resource  # Linux / macOS only
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024 / 1024 if sys.platform == "darwin" else rss / 1024  # bytes on macOS, KiB on Linux


def main():
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))

    start = time.time()
    status = "ok"
    try:
        runpy.run_path(str(script), run_name="__main__")
    except BaseException:
        status = "failed"
        raise
    finally:
        info = {
            "status": status,
            "wall_time_s": round(time.time() - start, 1),
            "peak_rss_mb": peak_rss_mb(),
            "host": platform.node(),
            "python": platform.python_version(),
        }
        try:
            import torch
            info["torch"] = torch.__version__
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                info["gpu"] = torch.cuda.get_device_name()
                info["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            else:
                info["gpu"] = None
                info["cpu_threads"] = torch.get_num_threads()
        except Exception as exc:  # never lose the timing because of this
            info["torch_error"] = repr(exc)
        Path("resources.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
