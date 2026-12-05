import torch
from simple_lama_inpainting import SimpleLama

def load_lama(device: str = "cpu"):
    original_load = torch.jit.load

    def patched_load(f, map_location=None, **kwargs):
        return original_load(f, map_location=device, **kwargs)

    try:
        torch.jit.load = patched_load
        return SimpleLama(device=device)
    finally:
        torch.jit.load = original_load
