"""Only A1 changes: task-specific 97% or 98% attention-mass roots.

The inherited relative six-pair costs, marginal route-gain allocator,
K/V independent version masks, rightward routes and storage are unchanged.
"""

import math

import torch

from sparse_cache import SparseCache as OriginalCache, F, SLOT
from fast_route_gain import allocate


class AdaptiveCache(OriginalCache):
    tau = 0.95
    budget_basis_points = 3461

    def payload_cap(self, length):
        if length == self._prefill_n:
            return self.flash_prefill_bytes
        return self.flash_final_bytes * F * length // self.flash_final_full_bytes

    def check(self):
        assert self.metadata_bytes() == self.planned_metadata()
        assert self.nbytes() <= self.payload_cap(self.n)

    def __init__(self, native, model, raw, stats, codec, method, flash_endpoints):
        self._prefill_n = native.get_seq_length()
        self.flash_prefill_bytes, self.flash_final_bytes, self.flash_final_full_bytes = flash_endpoints
        # Full precision coverage mass follows the original tau90 implementation.
        # Original BF16-reduced self.mass remains untouched for A2.
        self._prefill_coverage_mass = [
            torch.stack([stats[r, l]['coverage_mass'] for r in range(4)]).double().sum(0)
            for l in range(24)
        ]
        # One prefill query and one decode query have equal weight in the
        # historical average; the prefill contributes N query observations.
        self._coverage_cumulative = [x * self._prefill_n for x in self._prefill_coverage_mass]
        self.coverage_steps = 0
        self.coverage_violations = 0
        self.coverage_min = 1.0
        self.coverage_initial = None
        self.root_resurrections = 0
        super().__init__(native, model, raw, stats, codec, method)
        self.audit['policy'] = f'A1 tau={self.tau} historical attention-mass coverage; A2 original six-pair marginal route-gain; A3 original rightward routing'
        self.audit['a1_threshold'] = self.tau
        self.audit['initial_attention_mass_coverage_by_layer'] = self.coverage_initial

    def select(self, available):
        device = available.device
        length = available.shape[-1]
        roots = torch.zeros((24, length), dtype=torch.bool, device=device)
        recent = max(1, math.ceil(.2 * length))
        for layer in range(24):
            eligible = (available[layer, 0] & 8) != 0
            assert bool((eligible == ((available[layer, 1] & 8) != 0)).all())
            roots[layer, -recent:] = eligible[-recent:]
            # Decode uses only observed attention, with prefill weighted by
            # its actual N query positions. Deleted tokens keep past mass but
            # receive zero new mass and can never be selected again.
            mass = self._coverage_cumulative[layer]
            if len(mass) != length:
                raise AssertionError('A1 coverage-history length mismatch')
            total = mass.sum()
            assert bool(total > 0)
            score = self.peak[layer].float().masked_fill(~eligible | roots[layer], -torch.inf)
            order = torch.argsort(score, descending=True, stable=True)
            order = order[torch.isfinite(score[order])]
            current = mass[roots[layer]].sum()
            if bool(current < self.tau * total) and order.numel():
                cumulative = mass[order].cumsum(0)
                needed = int(torch.searchsorted(cumulative, (self.tau * total - current).clamp_min(0), right=False).item()) + 1
                roots[layer, order[:min(needed, order.numel())]] = True
            if self.tau == 1.0:
                roots[layer] = eligible
        root_limit = self.payload_cap(length) // (2 * SLOT)
        if int(roots.sum()) > root_limit:
            protected = torch.zeros_like(roots)
            protected[:, -recent:] = roots[:, -recent:]
            keep_count = root_limit - int(protected.sum())
            assert keep_count >= 0
            candidates = (roots & ~protected).flatten().nonzero().flatten()
            priorities = torch.stack(self.peak).flatten()[candidates]
            order = torch.argsort(priorities, descending=True, stable=True)
            roots = protected
            roots.flatten()[candidates[order[:keep_count]]] = True
        eligible = (available[:, 0] & 8) != 0
        if not bool((roots <= eligible).all()):
            self.root_resurrections += 1
            raise AssertionError('Root resurrection')
        coverages = [float((mass[roots[layer]].sum()/mass.sum()).item())
                     for layer, mass in enumerate(self._coverage_cumulative)]
        self.coverage_steps += 1
        self.coverage_violations += sum(x < self.tau - 1e-6 for x in coverages)
        self.coverage_min = min(self.coverage_min, min(coverages))
        if self.coverage_initial is None:
            self.coverage_initial = coverages

        # The following A2 block is byte-for-byte the allocation logic in the
        # original anchor75/sparse_cache.py, after its fixed-root A1 block.
        free = (self.payload_cap(length) - int(roots.sum()) * 2 * SLOT) // SLOT
        assert free >= 0
        costs = torch.stack(self.residual) * torch.stack(self.mass)[:, None, :, None]
        selected = allocate(costs, available, roots[:, None, :].expand(-1, 2, -1), free)
        assert bool(((selected & available) == selected).all())
        return selected

    def finish(self):
        # Observe current, already-masked decode attention before BaseCache
        # clears it. A2 continues to update its own self.mass unchanged.
        for layer in range(24):
            observed = torch.stack([self.observed[r, layer] for r in range(4)]).double().mean((0,1))
            self._coverage_cumulative[layer] = torch.cat((self._coverage_cumulative[layer],
                                                          observed.new_zeros(1))) + observed
        super().finish()
