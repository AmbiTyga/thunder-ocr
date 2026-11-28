"""Check the hardware and shader API used by Unlimited-OCR-2's SGLang MPS path."""
import platform
import sys


def check():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Metal inference requires native Apple Silicon macOS (arm64), not Linux or Rosetta.")
    import torch
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.13.0"):
        raise RuntimeError("SGLang's standard MPS runtime requires PyTorch 2.13 or newer.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch cannot access an MPS device on this Mac.")
    for name in ("compile_shader", "recommended_max_memory", "driver_allocated_memory"):
        if not callable(getattr(torch.mps, name, None)):
            raise RuntimeError(f"The installed PyTorch lacks torch.mps.{name}.")
    # Test execution, not just the presence of the Metal API.
    shader = torch.mps.compile_shader(
        "kernel void thunder_double(device float* x [[buffer(0)]], "
        "uint i [[thread_position_in_grid]]) { x[i] *= 2.0f; }")
    value = torch.ones(4, device="mps", dtype=torch.float32)
    shader.thunder_double(value)
    torch.mps.synchronize()
    if not torch.equal(value.cpu(), torch.full((4,), 2.0)):
        raise RuntimeError("The Metal shader execution check failed.")
    bf16 = torch.ones(4, device="mps", dtype=torch.bfloat16)
    if not torch.equal((bf16 + bf16).cpu().float(), torch.full((4,), 2.0)):
        raise RuntimeError("The BF16 MPS execution check failed.")
    print(f"Metal shader and BF16 checks passed with PyTorch {torch.__version__}.")


if __name__ == "__main__":
    try:
        check()
    except Exception as error:
        sys.exit(str(error))
