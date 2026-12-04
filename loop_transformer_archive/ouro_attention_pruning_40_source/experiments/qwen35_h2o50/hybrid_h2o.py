"""H2O pruning for Qwen3.5's six full-attention KV layers only."""
import torch
from transformers.cache_utils import DynamicLayer


class H2OLayer(DynamicLayer):
    def __init__(self, source, prefill_scores, keep=.5):
        super().__init__()
        self.__dict__.update(source.__dict__)
        self.logical_n = source.get_seq_length()
        self.keep = keep
        heads = source.keys.shape[1]
        self.positions = torch.arange(self.logical_n, device=source.keys.device).expand(heads, -1).clone()
        self.scores = prefill_scores.float().clone()
        self.pending = None
        self.delta = None
        self.compress()

    def get_seq_length(self):
        return self.logical_n

    def compress(self):
        capacity = max(1, int(self.logical_n * self.keep))
        if self.keys.shape[-2] <= capacity: return
        recent = capacity // 2
        hh = capacity - recent
        eligible = self.scores[:, :self.scores.shape[-1] - recent] if recent else self.scores
        best = eligible.topk(hh, dim=-1).indices.sort(dim=-1).values
        tail = torch.arange(self.scores.shape[-1] - recent, self.scores.shape[-1],
                            device=self.keys.device).expand(self.positions.shape[0], -1)
        idx = torch.cat((best, tail), dim=-1)
        self.keys = self.keys.gather(2, idx[None, :, :, None].expand(1, -1, -1, self.keys.shape[-1])).contiguous()
        self.values = self.values.gather(2, idx[None, :, :, None].expand(1, -1, -1, self.values.shape[-1])).contiguous()
        self.scores = self.scores.gather(1, idx)
        self.positions = self.positions.gather(1, idx)

    def update(self, key_states, value_states, *args, **kwargs):
        assert key_states.shape[-2] == value_states.shape[-2] == 1
        self.pending = (key_states, value_states)
        dense = []
        for old, new in ((self.keys, key_states), (self.values, value_states)):
            out = old.new_zeros((1, old.shape[1], self.logical_n + 1, old.shape[-1]))
            idx = self.positions[None, :, :, None].expand_as(old)
            out.scatter_(2, idx, old)
            out[:, :, -1:] = new
            dense.append(out)
        return tuple(dense)

    def observe(self, original, module, query, key, value, mask, *args, **kwargs):
        heads = self.keys.shape[1]
        groups = module.num_key_value_groups
        live = torch.zeros((heads, self.logical_n + 1), device=query.device, dtype=torch.bool)
        live.scatter_(1, self.positions, True)
        live[:, -1] = True
        live = live.repeat_interleave(groups, dim=0)
        extra = query.new_zeros((1, live.shape[0], 1, self.logical_n + 1))
        if mask is not None: extra = extra + mask[:, :, :, :self.logical_n + 1]
        mask = extra.masked_fill(~live[None, :, None, :], torch.finfo(query.dtype).min)
        output, attention = original(module, query, key, value, mask, *args, **kwargs)
        score = attention.sum(0).sum(1).reshape(heads, groups, self.logical_n + 1).mean(1)
        self.delta = torch.cat((score[:, :-1].gather(1, self.positions), score[:, -1:]), 1)
        return output, attention

    def finish(self):
        if self.pending is None or self.delta is None: raise AssertionError('Missing H2O decode update')
        self.keys = torch.cat((self.keys, self.pending[0]), dim=2)
        self.values = torch.cat((self.values, self.pending[1]), dim=2)
        self.scores = torch.cat((self.scores, self.scores.new_zeros((self.scores.shape[0], 1))), 1) + self.delta
        self.positions = torch.cat((self.positions, self.positions.new_full((self.positions.shape[0], 1), self.logical_n)), 1)
        self.logical_n += 1
        self.pending = self.delta = None
        self.compress()


def attention_indices(config):
    text = config.get_text_config(decoder=True)
    return [i for i, kind in enumerate(text.layer_types) if kind == 'full_attention']


def apply_h2o(cache, stats, config):
    indices = attention_indices(config)
    assert len(indices) == 6
    for i in indices:
        cache.layers[i] = H2OLayer(cache.layers[i], stats[i])
    return cache


def payload(cache, indices, logical_n):
    actual = sum(cache.layers[i].keys.numel() * cache.layers[i].keys.element_size() +
                 cache.layers[i].values.numel() * cache.layers[i].values.element_size() for i in indices)
    layer = cache.layers[indices[0]]
    full = len(indices) * 2 * layer.keys.shape[0] * layer.keys.shape[1] * logical_n * layer.keys.shape[-1] * layer.keys.element_size()
    return actual, full, actual / full


def linear_state_bytes(cache, indices):
    seen = set()
    def count(value):
        if isinstance(value, torch.Tensor):
            if id(value) in seen: return 0
            seen.add(id(value))
            return value.numel() * value.element_size()
        if isinstance(value, (list, tuple)): return sum(count(x) for x in value)
        if isinstance(value, dict): return sum(count(x) for x in value.values())
        return 0
    return sum(count(cache.layers[i].__dict__.get(name))
               for i in range(len(cache.layers)) if i not in indices
               for name in ('conv_states', 'recurrent_states'))
