"""The FlashAttention baseline without a GPU: its parameters, launches and build. Whether it is right, the GPU session
checks, against our own kernel and an fp64 reference."""

from __future__ import annotations

import gzip
import hashlib
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import flash  # noqa: E402


class Recorder(flash.FlashDecode):
    def __init__(self, *args):
        super().__init__(*args, device="cpu")
        self.launches = []

    def _launch(self, name, grid, params, shared):
        self.launches.append((name, grid, params.copy(), shared))


def _step(b, batch, blocks):
    h, d = b.heads, b.dim
    q = torch.zeros((batch, h * b.group, d), dtype=torch.bfloat16)
    k, v = torch.zeros((2, batch, h, d), dtype=torch.bfloat16)
    tables, lens = torch.zeros((batch, blocks), dtype=torch.int32), torch.zeros(batch, dtype=torch.int32)
    out = b.decode(1, q, k, v, tables, lens, 0.125)
    return q, k, v, tables, lens, out


def test_the_build_is_the_one_described_and_takes_this_struct():
    elf = gzip.decompress((flash.HERE / "flash.cubin.gz").read_bytes())
    assert hashlib.sha256(elf).hexdigest() == flash.BUILD["cubin_sha256"]
    (sections,), (count, names) = struct.unpack_from("<Q", elf, 40), struct.unpack_from("<HH", elf, 60)
    headers = [struct.unpack_from("<IIQQQQ", elf, sections + 64 * i) for i in range(count)]
    start = headers[names][4]
    banks = {elf[start + h[0] : elf.index(b"\0", start + h[0])].decode(): h[5] for h in headers}
    banks = {name.removeprefix(".nv.constant0."): size for name, size in banks.items() if "constant0" in name}
    want = {f"{kind}_{d}" for d in (64, 128) for kind in ("decode", "decode_split")}
    assert banks.keys() == want | {f"combine_{d}_{log}" for d in (64, 128) for log in range(1, 5)}
    assert set(banks.values()) == {352 + flash.PARAMS.itemsize}, "sm_89 puts parameters at byte 352 of bank 0"


def test_fields_do_not_overlap():
    used = np.zeros(flash.PARAMS.itemsize, dtype=int)
    for dtype, offset in flash.PARAMS.fields.values():
        used[offset : offset + dtype.itemsize] += 1
        assert offset % dtype.itemsize == 0
    assert used.max() == 1


def test_a_full_batch_is_one_launch():
    b = Recorder(2, 8, 2, 128, 40)
    q, k, v, tables, lens, out = _step(b, 32, 3)
    ((name, grid, p, shared),) = b.launches
    assert (name, grid, shared) == ("decode_128", (1, 32, 8), 81920)
    assert (p["q_ptr"], p["o_ptr"], p["knew_ptr"]) == (q.data_ptr(), out.data_ptr(), k.data_ptr())
    assert (p["block_table"], p["block_table_batch_stride"], p["cu_seqlens_k"]) == (
        tables.data_ptr(),
        3,
        lens.data_ptr(),
    )
    # Element (batch, group member, head, dim) of q, and (block, token, head, dim) of the pool.
    assert (p["q_batch_stride"], p["q_row_stride"], p["q_head_stride"]) == (16 * 128, 128, 2 * 128)
    assert p["v_ptr"] == b.pool[1, 1].data_ptr()
    assert (p["v_batch_stride"], p["v_row_stride"], p["v_head_stride"]) == b.pool[1, 1].stride()[:3]
    assert (p["seqlen_q"], p["seqlen_k"], p["seqlen_knew"], p["num_splits"]) == (2, 768, 1, 1)
    assert p["scale_softmax_log2"] == pytest.approx(0.125 / math.log(2))


def test_a_small_batch_is_split_and_combined():
    b = Recorder(2, 4, 8, 64, 40)
    _step(b, 1, 8)
    (split, combine) = b.launches
    n = int(split[2]["num_splits"])
    assert split[:2] == ("decode_split_64", (1, n, 4)) and 2 <= n <= 8
    assert combine[:2] == (f"combine_64_{math.ceil(math.log2(n))}", (4 * 8 // 8, 1, 1)) and combine[3] == 0
    assert split[2]["oaccum_ptr"] and split[2]["softmax_lseaccum_ptr"]


@pytest.mark.parametrize(
    ("case", "splits"),  # worked out by hand from num_splits_heuristic, for the 36 processors of the laptop RTX 4070
    [((256, 72, 512, 128), 1), ((58, 72, 4096, 128), 1), ((57, 72, 4096, 128), 5), ((8, 72, 2048, 128), 8)],
)
def test_the_split_heuristic(case, splits):
    assert flash.num_splits(*case) == splits
