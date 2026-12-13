import torch


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {name}")
    return device


def transfer_tokens(tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Transfer compact FP16 cache rows before casting them to float on the GPU."""
    if device.type == "mps":
        # NumPy-backed batches can be released before a queued nonblocking copy
        # consumes their storage, especially during evaluation. Finish the copy first.
        return tokens.to(device=device, non_blocking=False).float()
    return tokens.to(device=device, dtype=torch.float32)
