"""Control: same gain proxy, metadata and representation, coupled K/V choices.

Prepared for causal ablation; not part of the frozen independent evaluation.
"""
import torch
from gain_cache import GainCache, F, BASE, EXTRA


class TiedGainCache(GainCache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit['policy'] = 'same gain proxy; coupled K/V; low {4}; high {1,2,4}'

    def select(self, eligible):
        metadata = 24 * 2 * self.n * 5 + self.propagation.numel() * self.propagation.element_size()
        # A tied decision consumes two K/V bundles. Unusable remainder <2*EXTRA.
        count = (F * self.n // 2 - 24 * 2 * self.n * BASE - metadata) // (2 * EXTRA)
        allowed = eligible.all(1)
        scores = torch.stack(self.gain).sum(1).masked_fill(~allowed, -torch.inf)
        assert 0 <= count <= int(allowed.sum())
        assert bool(torch.isfinite(scores[allowed]).all())
        keep = torch.zeros_like(allowed)
        if count:
            keep.flatten()[scores.flatten().topk(count).indices] = True
        return keep[:, None].expand(-1, 2, -1).clone()
