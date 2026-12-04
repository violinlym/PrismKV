"""Independent K/V bundles, charged native payload and cumulative gain metadata.

Single-token replacement response is a local proxy, not joint/downstream loss.
The fixed {4}/{1,2,4} choices isolate allocation from version-set search.
"""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

F = 24 * 4 * 2 * 16 * 128 * 2
BASE = 16 * 128 * 2
EXTRA = 2 * BASE


def replacement_gain(k, v, base_k, base_v, st, propagation):
    q, a, o = (st[name].float() for name in ('q', 'a', 'o'))
    delta = torch.einsum('hqd,hnd->hqn', q, base_k.float() - k.float()) / (128 ** .5)
    safe = a.clamp(1e-12, 1 - 1e-7)
    changed = torch.sigmoid(torch.logit(safe) + delta)
    beta = torch.where(a > 0, (changed - safe) / (1 - safe), 0.)
    vf = v.float()
    energy = (vf.square().sum(-1)[:, None] + o.square().sum(-1)[:, :, None]
              - 2 * torch.einsum('hqd,hnd->hqn', o, vf)).clamp_min(0)
    kg = (beta.square() * energy).mean(1)
    vg = a.square().mean(1) * (vf - base_v.float()).square().sum(-1)
    return (torch.stack((kg, vg)) * propagation[None, :, None]).sum(1)


class GainCache(DynamicCache):
    def __init__(self, native, model, raw, stats, codec, method):
        super().__init__()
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
            gain = sum(replacement_gain(x[0, r], x[1, r], x[0, 3], x[1, 3],
                                        stats[r, l], self.propagation[l, r]) for r in (0, 1))
            self.gain.append(gain)
        keep = self.select(torch.ones(24, 2, self.n, dtype=torch.bool, device='cuda'))
        for l, x in enumerate(source):
            self.root.append(x[:, 3].clone())
            self.extra.append([x[k, [0, 1]][:, :, keep[l, k]].permute(1, 2, 0, 3).contiguous()
                               for k in range(2)])
            self.high.append(keep[l].clone())
        self.audit = dict(policy='independent K/V gain; low {4}; high {1,2,4}',
                          prefill_high_by_layer_kind=keep.sum(-1).tolist(),
                          prefill_proxy_retained=float(torch.stack(self.gain)[keep].sum()))
        raw.clear(); stats.clear()
        self.full_initial = F * self.n
        self.initial_bytes, self.initial_metadata = self.nbytes(), self.metadata_bytes()
        self.check()

    def select(self, eligible):
        metadata = 24 * 2 * self.n * 5 + self.propagation.numel() * self.propagation.element_size()
        count = (F * self.n // 2 - 24 * 2 * self.n * BASE - metadata) // EXTRA
        scores = torch.stack(self.gain).masked_fill(~eligible, -torch.inf)
        assert 0 <= count <= int(eligible.sum())
        assert bool(torch.isfinite(scores[eligible]).all())
        keep = torch.zeros_like(eligible)
        if count:
            keep.flatten()[scores.flatten().topk(count).indices] = True
        return keep

    def get_seq_length(self, layer_idx=0): return self.n
    def get_mask_sizes(self, cache_position, layer_idx=0): return self.n + cache_position.shape[0], 0
    def get_max_cache_shape(self, layer_idx=0): return -1

    def history(self, l, r):
        result = []
        for kind in range(2):
            x = self.root[l][kind]
            if r < 2 and self.extra[l][kind].shape[1]:
                idx = (self.high[l][kind].long().cumsum(0) - 1).clamp_min(0)
                value = self.extra[l][kind][:, idx, r]
                x = torch.where(self.high[l][kind][None, :, None], value, x)
            result.append(x)
        return torch.stack(result)

    def update(self, k, v, layer_idx, cache_kwargs=None):
        r, l = divmod(layer_idx, 24)
        self.current[r, l] = torch.stack((k[0], v[0]))
        x = self.history(l, r)
        return torch.cat((x[0][None], k), -2), torch.cat((x[1][None], v), -2)

    def attention(self, original, module, q, k, v, mask, *args, **kwargs):
        out, w = original(module, q, k, v, mask, *args, **kwargs)
        r, l = divmod(self.calls % 96, 24)
        self.calls += 1
        if r < 2:
            self.observed[r, l] = dict(q=q[0].clone(), a=w[0].clone(),
                                      o=out[0].transpose(0, 1).clone())
        return out, w

    def finish(self):
        new = []
        for l in range(24):
            x = torch.stack([self.current[r, l] for r in range(4)], 1)
            new.append(x)
            base = torch.cat((self.root[l], x[:, 3]), 2)
            added = self.gain[l].new_zeros(2, self.n + 1)
            for r in (0, 1):
                actual = torch.cat((self.history(l, r), x[:, r]), 2)
                added += replacement_gain(actual[0], actual[1], base[0], base[1],
                                          self.observed[r, l], self.propagation[l, r])
            self.gain[l] = torch.cat((self.gain[l], self.gain[l].new_zeros(2, 1)), 1) + added
        self.n += 1
        eligible = torch.stack([torch.cat((h, torch.ones(2, 1, device='cuda', dtype=torch.bool)), 1)
                                for h in self.high])
        keep = self.select(eligible)
        for l, x in enumerate(new):
            self.root[l] = torch.cat((self.root[l], x[:, 3]), 2)
            for kind in range(2):
                appended = x[kind, [0, 1]].permute(1, 2, 0, 3).contiguous()
                available = torch.cat((self.extra[l][kind], appended), 1)
                self.extra[l][kind] = available[:, keep[l, kind, eligible[l, kind]]].contiguous()
            self.high[l] = keep[l].clone()
        self.audit['final_high_by_layer_kind'] = keep.sum(-1).tolist()
        self.current.clear(); self.observed.clear(); self.raw.clear(); self.stats.clear()
        self.check()

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.root + [t for pair in self.extra for t in pair])

    def metadata_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.gain + self.high + [self.propagation])

    def check(self):
        assert self.nbytes() + self.metadata_bytes() <= F * self.n // 2
