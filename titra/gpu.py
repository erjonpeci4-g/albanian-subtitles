"""Finds NVIDIA's maths libraries for CTranslate2 on Windows, wherever pip put them, and opens them once."""
import ctypes
import site
import sys
from pathlib import Path


def prepare():
    """True if the graphics card can be used."""
    if sys.platform == 'win32':
        places = [Path(p) for p in site.getsitepackages()]
        found = [d for p in places for d in (p / 'nvidia/cublas/bin', p / 'nvidia/cudnn/bin', p / 'torch/lib') if d.is_dir()]
        for name in ('cublasLt64_12.dll', 'cublas64_12.dll'):
            for folder in found:
                if (folder / name).exists():
                    try:
                        ctypes.CDLL(str(folder / name))
                        break
                    except OSError:
                        pass
    import ctranslate2
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
