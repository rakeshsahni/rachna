"""Hardware detection: GPU/CPU/MPS auto-detection and model recommendations."""

import logging
import platform
import subprocess

log = logging.getLogger(__name__)


def detect_device() -> dict:
    """Detect available compute device and return info dict."""
    info = {
        "device": "cpu",
        "device_name": "CPU",
        "vram_gb": 0,
        "platform": platform.system(),
        "arch": platform.machine(),
        "ram_gb": _get_ram_gb(),
    }

    try:
        import torch

        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["device_name"] = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_mem
            info["vram_gb"] = round(vram / (1024**3), 1)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["device"] = "mps"
            info["device_name"] = _get_apple_chip_name()
            info["vram_gb"] = info["ram_gb"]  # shared memory on Apple Silicon
    except ImportError:
        pass

    return info


def get_torch_device() -> str:
    """Return the best available torch device string."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_torch_dtype():
    """Return appropriate dtype for the current device.

    - CUDA: float16 (standard, always works)
    - MPS (Apple Silicon): float16 (supported in PyTorch 2.0+ for inference)
    - CPU: float32 (float16 not accelerated on CPU)
    """
    import torch

    device = get_torch_device()
    if device == "cuda":
        return torch.float16
    if device == "mps":
        # MPS supports float16 inference in PyTorch 2.0+
        # Verify with a quick test to catch edge cases on older PyTorch
        try:
            t = torch.zeros(1, dtype=torch.float16, device="mps")
            del t
            return torch.float16
        except Exception:
            log.warning("MPS float16 not supported, falling back to float32")
            return torch.float32
    return torch.float32


def recommend_models(info: dict | None = None) -> dict:
    """Recommend models based on hardware capabilities."""
    from rachna.utils.models import recommend_llm, recommend_stt, LLM_MODELS, STT_MODELS

    if info is None:
        info = detect_device()

    ram = info.get("ram_gb", 0)

    llm_id = recommend_llm(ram)
    stt_id = recommend_stt(ram)

    llm_info = LLM_MODELS.get(llm_id)
    stt_info = STT_MODELS.get(stt_id)

    return {
        "llm_model": llm_id,
        "llm_name": llm_info.name if llm_info else llm_id,
        "llm_size": f"{llm_info.size_gb}GB" if llm_info else "?",
        "image_model": "sdxl-turbo",
        "stt_model": stt_id,
        "stt_name": stt_info.name if stt_info else stt_id,
        "stt_size": f"{stt_info.size_gb}GB" if stt_info else "?",
    }


def _get_ram_gb() -> int:
    """Get system RAM in GB. Works on macOS, Linux, and Windows."""
    # Try psutil first (works everywhere, installed as transitive dep)
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024**3))
    except ImportError:
        pass

    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
            return round(int(out.strip()) / (1024**3))
        except Exception:
            pass
    elif system == "Linux":
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2))
        except Exception:
            pass
    elif system == "Windows":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulonglong = ctypes.c_ulonglong
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", c_ulonglong),
                    ("ullAvailPhys", c_ulonglong),
                    ("ullTotalPageFile", c_ulonglong),
                    ("ullAvailPageFile", c_ulonglong),
                    ("ullTotalVirtual", c_ulonglong),
                    ("ullAvailVirtual", c_ulonglong),
                    ("ullAvailExtendedVirtual", c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3))
        except Exception:
            pass

    return 0


def _get_apple_chip_name() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        )
        return out.strip()
    except Exception:
        return "Apple Silicon (MPS)"
