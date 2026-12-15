"""Standalone snapshot of verified FSDP2 tensor reconstruction; avoids importing training runtime."""

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard


def _local_tensor(value: torch.Tensor) -> torch.Tensor:
    local = value.to_local() if isinstance(value, DTensor) else value
    if type(local) is not torch.Tensor:
        raise ValueError(
            "Only plain tensors and one-dimensional DTensors are supported; ShardedTensor is unsupported"
        )
    if (
        local.device.type != "cpu"
        or local.layout != torch.strided
        or local.is_quantized
        or local.is_complex()
    ):
        raise ValueError("Expected a dense, real, non-quantized CPU tensor")
    if local.is_floating_point() and not torch.isfinite(local).all():
        raise ValueError("Checkpoint contains non-finite weights")
    return local


def reconstruct_tensor(
    values: list[torch.Tensor], shape: tuple[int, ...]
) -> torch.Tensor:
    """Reconstruct a tensor and verify exact pre-cast round-trip to every local shard."""
    local = [_local_tensor(value) for value in values]
    if len({tensor.dtype for tensor in local}) != 1:
        raise ValueError("Dtype disagreement across ranks")
    distributed = [isinstance(value, DTensor) for value in values]
    if any(distributed) and not all(distributed):
        raise ValueError("Mixed DTensor/plain representation across ranks")
    if not any(distributed):
        if any(tuple(tensor.shape) != shape for tensor in local):
            raise ValueError(
                "Plain tensors must have the full schema shape; ambiguous plain sharding is unsupported"
            )
        if any(not torch.equal(local[0], tensor) for tensor in local[1:]):
            raise ValueError("Plain tensor replicas disagree")
        return local[0].clone().contiguous()

    first = values[0]
    mesh = first.device_mesh.mesh
    placements = first.placements
    if (
        mesh.ndim != 1
        or len(placements) != 1
        or sorted(mesh.tolist()) != list(range(len(values)))
    ):
        raise ValueError(
            "Only a one-dimensional FSDP mesh covering every rank is supported"
        )
    if first.device_mesh.mesh_dim_names and "tp" in first.device_mesh.mesh_dim_names:
        raise ValueError("Tensor-parallel checkpoints are unsupported")
    placement = placements[0]
    if type(placement) not in (Shard, Replicate):
        raise ValueError(f"Unsupported DTensor placement: {placement}")
    for value in values:
        if (
            tuple(value.shape) != shape
            or value.dtype != local[0].dtype
            or value.placements != placements
            or not torch.equal(value.device_mesh.mesh, mesh)
            or value.device_mesh.mesh_dim_names != first.device_mesh.mesh_dim_names
            or value.device_mesh.device_type != first.device_mesh.device_type
            or value.stride() != first.stride()
        ):
            raise ValueError("DTensor shape, mesh or placement disagreement")

    if isinstance(placement, Replicate):
        if any(
            tuple(tensor.shape) != shape or not torch.equal(local[0], tensor)
            for tensor in local
        ):
            raise ValueError("DTensor replicas disagree with shape or values")
        return local[0].clone().contiguous()

    dim = placement.dim
    if not 0 <= dim < len(shape):
        raise ValueError("Invalid sharding dimension")
    ordered = [local[rank] for rank in mesh.tolist()]
    chunk = (shape[dim] + len(values) - 1) // len(values)
    extents = []
    for coordinate, tensor in enumerate(ordered):
        expected = list(shape)
        expected[dim] = max(0, min(chunk, shape[dim] - coordinate * chunk))
        if tuple(tensor.shape) != tuple(expected):
            raise ValueError(
                "Invalid local shard extent (including uneven/empty shards)"
            )
        extents.append(expected[dim])
    merged = torch.cat(ordered, dim=dim).contiguous()
    offset = 0
    for tensor, extent in zip(ordered, extents, strict=True):
        if not torch.equal(merged.narrow(dim, offset, extent), tensor):
            raise ValueError("Source shard round-trip failed")
        offset += extent
    return merged
