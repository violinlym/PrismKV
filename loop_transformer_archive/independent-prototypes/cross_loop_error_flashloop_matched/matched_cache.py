"""Anchor Route with a measured per-step written-payload cap."""
import math
import torch

from sparse_cache import SparseCache, SLOT
from fast_route_gain import allocate

class MatchedCache(SparseCache):
    def __init__(self, native, model, stats, cap):
        self.payload_cap = cap
        super().__init__(native, model, {}, stats, {}, 'anchor_route_flashloop_matched')

    def select(self, available):
        roots = (available[:,0] & 8).bool()
        assert torch.equal(roots, (available[:,1] & 8).bool())
        root_limit = self.payload_cap // (2 * SLOT)
        if int(roots.sum()) > root_limit:
            protected = torch.zeros_like(roots)
            recent = max(1, math.ceil(.2 * self.n))
            protected[:, -recent:] = roots[:, -recent:]
            required = int(protected.sum())
            assert required <= root_limit
            candidates = (roots & ~protected).flatten().nonzero().flatten()
            priorities = torch.stack(self.peak).flatten()[candidates]
            order = torch.argsort(priorities, descending=True, stable=True)
            roots = protected
            roots.flatten()[candidates[order[:root_limit-required]]] = True
        extra = self.payload_cap // SLOT - 2*int(roots.sum())
        costs = torch.stack(self.residual) * torch.stack(self.mass)[:, None, :, None]
        selected = allocate(costs, available, roots[:, None, :].expand(-1, 2, -1), extra)
        assert torch.equal(selected & available, selected)
        return selected

    def check(self):
        assert self.metadata_bytes() == self.planned_metadata()
        assert self.nbytes() <= self.payload_cap
