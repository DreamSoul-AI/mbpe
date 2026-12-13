"""Reuse causally equivalent boundary logits for exact full-image prefix scoring."""
import torch


def target_partition(ids, endpoints):
    """Split target indices into complete-token boundaries and inside-merge positions."""
    boundaries = endpoints[:-1]
    interiors = [endpoint - 1 for token, endpoint in zip(ids, endpoints, strict=True) if token == 256]
    return boundaries, interiors


def prefix_totals(ids, endpoints):
    """Count actual input positions over all targets and how many prefixes merge."""
    merged_offsets = [offset for offset, token in enumerate(ids) if token == 256]
    boundaries = len(ids) - 1
    actual_positions = boundaries * (boundaries + 1) // 2
    actual_positions += sum(offset + 1 for offset in merged_offsets)
    affected = endpoints[-1] - endpoints[merged_offsets[0]] if merged_offsets else 0
    return actual_positions, affected


def full_prefix_log_probs(forward, table, ids, endpoints, topology, predict_interior):
    boundaries, interiors = target_partition(ids, endpoints)
    device = table.device
    positions = torch.tensor([boundaries], device=device)
    logits = forward(table[ids[:-1]][None], positions, topology)
    if logits.shape != (1, len(boundaries), 256):
        raise ValueError("Boundary forward must consume one position per complete input token")
    result = torch.empty((endpoints[-1], 256), dtype=torch.float32, device=device)
    result[boundaries] = logits[0].float().log_softmax(-1)
    for target in interiors:
        result[target] = predict_interior(target)
    return result
