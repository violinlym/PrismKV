"""Prefix-constrained, equal-byte slot allocation via concave envelopes.

An increasing-return pair is an indivisible two-slot offer; decreasing-return
increments are one-slot offers. One boundary slot is repaired explicitly.
This is a discrete heuristic, not a claim of exact global optimality.
"""
import torch


def allocate_prefix(gains, caps, budget):
    shape = caps.shape
    g = gains.reshape(-1, 2)
    cap = caps.reshape(-1).long()
    assert bool(torch.isfinite(g).all()) and bool((g >= 0).all())
    assert 0 <= budget <= int(cap.sum())
    convex = (cap == 2) & (g[:, 1] > g[:, 0])
    valid = torch.stack((cap >= 1, (cap >= 2) & ~convex), 1)
    scores = torch.stack((torch.where(convex, g.mean(1), g[:, 0]), g[:, 1]), 1)
    scores = scores.masked_fill(~valid, -torch.inf)
    costs = torch.stack((torch.where(convex, 2, 1), torch.ones_like(cap)), 1) * valid
    order = scores.flatten().argsort(descending=True, stable=True)
    ordered_cost = costs.flatten()[order]
    selected = (ordered_cost.cumsum(0) <= budget) & (ordered_cost > 0)
    count = torch.zeros_like(cap)
    count.scatter_add_(0, order[selected] // 2, ordered_cost[selected])
    remaining = budget - int(count.sum())
    assert remaining in (0, 1)
    if remaining:
        marginal = g.gather(1, count.clamp_max(1)[:, None]).squeeze(1)
        marginal = marginal.masked_fill(count >= cap, -torch.inf)
        idx = marginal.argmax()
        assert bool(torch.isfinite(marginal[idx]))
        count[idx] += 1

    # Protect a feasible FTS-shaped allocation when enough first slots exist.
    # Directory overhead means not every group can receive a first slot at 50%.
    if budget <= int((cap >= 1).sum()):
        baseline = torch.zeros_like(cap)
        if budget:
            baseline[g[:, 0].masked_fill(cap < 1, -torch.inf).topk(budget).indices] = 1
        value = (g[:, 0] * (count >= 1) + g[:, 1] * (count >= 2)).sum()
        base_value = (g[:, 0] * baseline).sum()
        if bool(base_value >= value):
            count = baseline
    assert int(count.sum()) == budget and bool((count <= cap).all())
    return count.to(torch.uint8).reshape(shape)
