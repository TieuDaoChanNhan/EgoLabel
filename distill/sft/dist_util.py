"""Data parallel over the GPUs given by torchrun; everything is a no-op when started without torchrun.

Every rank holds the full model (LoRA weights identical on all ranks), computes the gradient of its share
of each batch, and the gradients are summed across ranks before the optimizer step, so a step is the same
update as on one GPU. Only rank 0 prints, logs and saves.
"""
import os
import sys

import torch
import torch.distributed as dist


def gpus_per_rank() -> int:
    """EGOLABEL_GPUS_PER_RANK > 1: each rank spreads one model copy over that many GPUs (for models larger
    than one GPU); rank r uses GPUs r*k .. r*k+k-1."""
    return int(os.environ.get("EGOLABEL_GPUS_PER_RANK", "1"))


def setup() -> tuple[int, int, int]:
    """(world size, rank, first GPU of this rank); joins the process group when started by torchrun."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0")) * gpus_per_rank()
    if torch.cuda.is_available() and gpus_per_rank() > 1:
        torch.cuda.set_device(local)
    if world > 1:
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
        if rank:
            sys.stdout = open(os.devnull, "w")  # progress is printed by rank 0 only; errors still reach stderr
    return world, rank, local


def broadcast_params(params, world: int) -> None:
    """Make every rank start from rank 0's weights."""
    if world > 1:
        dev = torch.device("cuda", torch.cuda.current_device())
        for p in params:   # through the rank's first GPU: a model spread over GPUs has parameters on several
            t = p.data.to(dev)
            dist.broadcast(t, 0)
            p.data.copy_(t)


def all_reduce_grads(params, world: int) -> None:
    """Sum the gradients of all ranks (a rank that trained on nothing contributes zeros)."""
    if world == 1:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    dev = torch.device("cuda", torch.cuda.current_device())
    flat = torch.cat([p.grad.flatten().to(dev) for p in params])
    dist.all_reduce(flat)
    o = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[o:o + n].view_as(p))
        o += n


def all_reduce_sum(x: float, world: int) -> float:
    if world == 1:
        return x
    t = torch.tensor([x], dtype=torch.float64, device="cuda")
    dist.all_reduce(t)
    return t.item()


def finish(world: int) -> None:
    if world > 1:
        dist.destroy_process_group()
