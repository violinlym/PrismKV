"""Tests substantive route semantics, not model accuracy or optimality claims."""
import random
from route_gain import PAIRS, allocate, route_loss

x = [[2., 2., 1., 1.], [1.5, 1., 1., 1.]]
costs = [[(v[r]-v[s])**2 / v[r]**2 for r, s in PAIRS] for v in x]
m, info = allocate(costs, [15, 15], [True, True], 2)
assert m == [10, 9] and info['survivor_route_loss'] == 0
assert route_loss(costs[0], 11) + route_loss(costs[1], 8) > 0

# Independent routing oracle and arbitrary (including non-monotone) pair costs.
rng = random.Random(20261115)
for _ in range(40):
    cc = [[rng.random() for _ in PAIRS] for g in range(8)]
    av = [8 | rng.randrange(8) for g in range(8)]
    live = [bool(rng.randrange(2)) for g in range(8)]
    previous = float('inf')
    for budget in range(10):
        masks, audit = allocate(cc, av, live, budget)
        total = 0.
        for c, a, yes, mask in zip(cc, av, live, masks):
            assert mask & a == mask and bool(mask) == yes
            if mask:
                for r in range(3):
                    retained = [s for s in range(4) if mask & (1 << s)]
                    target = min(s for s in retained if s >= r)
                    if target != r:
                        total += c[PAIRS.index((r, target))]
        assert abs(total-audit['survivor_route_loss']) < 1e-10
        assert total <= previous + 1e-10
        assert sum(mask.bit_count()-int(yes) for mask, yes in zip(masks, live)) <= budget
        previous = total
print('PASS: redundant-version counterexample, independent routing oracle, budgets, unavailable versions')
