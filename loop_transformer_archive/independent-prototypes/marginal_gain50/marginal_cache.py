import sys
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'independent_gain50'))
from gain_cache import GainCache, replacement_gain, F, BASE
from allocator import allocate_prefix


class MarginalCache(GainCache):
    """Native {4}/{1,4}/{1,2,4} cache with independent K/V prefix counts."""
    def __init__(self, native, model, raw, stats, codec, method):
        DynamicCache.__init__(self)
        self.layers = [DynamicLayer() for _ in range(96)]
        self.raw, self.stats = raw, stats
        self.n = native.get_seq_length()
        self.calls = 0
        self.current, self.observed = {}, {}
        self.root, self.extra, self.high, self.gain = [], [], [], []
        self.propagation = torch.stack([codec[l]['propagation'] for l in range(24)]).clone()
        source = []
        for l in range(24):
            x = torch.stack([torch.stack([getattr(native.layers[r * 24 + l], name)[0]
                             for r in range(4)]) for name in ('keys', 'values')])
            source.append(x)
            self.gain.append(torch.stack([
                replacement_gain(x[0, r], x[1, r], x[0, 3], x[1, 3],
                                 stats[r, l], self.propagation[l, r]) for r in (0, 1)], -1))
        counts = self.select(torch.full((24, 2, self.n), 2, dtype=torch.uint8, device='cuda'))
        versions = torch.arange(2, device='cuda')
        for l, x in enumerate(source):
            self.root.append(x[:, 3].clone())
            self.extra.append([x[k, [0, 1]].permute(1, 2, 0, 3)[:, versions < counts[l, k, :, None]].contiguous()
                               for k in range(2)])
            self.high.append(counts[l].clone())
        self.audit = dict(policy='independent cumulative marginal gain; sets {4}/{1,4}/{1,2,4}',
                          prefill_extra_by_layer_kind=counts.sum(-1).tolist(),
                          prefill_groups_by_total_versions=torch.bincount(counts.flatten().long(), minlength=3).tolist(),
                          allocation='concave-envelope offers and one-slot repair; feasible first-slot fallback; heuristic')
        raw.clear(); stats.clear()
        self.full_initial = F * self.n
        self.initial_bytes, self.initial_metadata = self.nbytes(), self.metadata_bytes()
        self.check()

    def select(self, eligible):
        metadata = 48 * self.n * 9 + self.propagation.numel() * self.propagation.element_size()
        count = (F * self.n // 2 - 48 * self.n * BASE - metadata) // BASE
        return allocate_prefix(torch.stack(self.gain), eligible, count)

    def history(self, l, r):
        result = []
        for kind in range(2):
            x = self.root[l][kind]
            if r < 2 and self.extra[l][kind].shape[1]:
                counts = self.high[l][kind].long()
                idx = (counts.cumsum(0) - counts + r).clamp_max(self.extra[l][kind].shape[1] - 1)
                value = self.extra[l][kind][:, idx]
                x = torch.where((counts > r)[None, :, None], value, x)
            result.append(x)
        return torch.stack(result)

    def finish(self):
        new = []
        for l in range(24):
            x = torch.stack([self.current[r, l] for r in range(4)], 1)
            new.append(x)
            base = torch.cat((self.root[l], x[:, 3]), 2)
            added = []
            for r in (0, 1):
                actual = torch.cat((self.history(l, r), x[:, r]), 2)
                added.append(replacement_gain(actual[0], actual[1], base[0], base[1],
                                               self.observed[r, l], self.propagation[l, r]))
            self.gain[l] = torch.cat((self.gain[l], self.gain[l].new_zeros(2, 1, 2)), 1) + torch.stack(added, -1)
        self.n += 1
        eligible = torch.stack([torch.cat((h, torch.full((2, 1), 2, device='cuda', dtype=torch.uint8)), 1)
                                for h in self.high])
        counts = self.select(eligible)
        versions = torch.arange(2, device='cuda')
        for l, x in enumerate(new):
            self.root[l] = torch.cat((self.root[l], x[:, 3]), 2)
            for kind in range(2):
                appended = x[kind, [0, 1], :, 0].permute(1, 0, 2).contiguous()
                available = torch.cat((self.extra[l][kind], appended), 1)
                have = versions < eligible[l, kind, :, None]
                want = versions < counts[l, kind, :, None]
                self.extra[l][kind] = available[:, want[have]].contiguous()
            self.high[l] = counts[l].clone()
        self.audit['final_extra_by_layer_kind'] = counts.sum(-1).tolist()
        self.audit['final_groups_by_total_versions'] = torch.bincount(counts.flatten().long(), minlength=3).tolist()
        self.current.clear(); self.observed.clear(); self.raw.clear(); self.stats.clear()
        self.check()
