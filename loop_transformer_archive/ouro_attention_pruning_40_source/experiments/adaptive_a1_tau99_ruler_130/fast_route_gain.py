"""Exact C++ port of the four-loop Python heap allocator; metadata unchanged."""
import ctypes
from pathlib import Path

import numpy as np
import torch

PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
LIB = ctypes.CDLL(str(Path(__file__).with_name('libroute_gain.so')))
LIB.allocate_route_gain.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8),
]
LIB.allocate_route_gain.restype = ctypes.c_int


def allocate(costs, available, live, extra_slots):
    device = available.device
    shape = available.shape
    c = np.ascontiguousarray(costs.detach().cpu().reshape(-1, 6).numpy(),
                             dtype=np.float32)
    a = np.ascontiguousarray(available.detach().cpu().reshape(-1).numpy(),
                             dtype=np.uint8)
    l = np.ascontiguousarray(live.detach().cpu().reshape(-1).numpy(),
                             dtype=np.uint8)
    if len(c) != len(a) or len(c) != len(l):
        raise ValueError('Shape mismatch')
    out = np.empty(len(a), dtype=np.uint8)
    used = LIB.allocate_route_gain(
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(a), extra_slots,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    if used < 0:
        raise ValueError(f'Allocator error {used}')
    return torch.from_numpy(out.reshape(shape)).to(device)
