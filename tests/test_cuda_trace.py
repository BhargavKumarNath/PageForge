"""Does a decode step do anything that a CUDA graph cannot hold? Needs the CUDA build of torch, but no GPU.

    uv sync --extra cu13 && uv run --no-sync pytest tests/test_cuda_trace.py

Fake tensors on a "cuda" device go through the real engine. They have no data, so this finds a wrong device or a wait
for the GPU, not a wrong result.
"""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

pytest.importorskip("_pageforge")

from pageforge.backend import Backend  # noqa: E402
from pageforge.engine import Engine  # noqa: E402
from tests.test_cache_cpu import MODELS, N_LAYERS  # noqa: E402

pytestmark = pytest.mark.skipif(torch.version.cuda is None, reason="not run: needs the CUDA build of torch")


class FakeCuda(Backend):
    """Buffers on a fake device, and launches that only check where their tensors are."""

    def __init__(self, *args) -> None:
        super().__init__(*args, "cuda")

    def _to_device(self, x):
        return torch.empty(x.shape, dtype=x.dtype, device="cuda")

    def _launch(self, name, blocks, args):
        assert all(a.device.type == "cuda" for a in args if isinstance(a, torch.Tensor))
        self.work["launches"] += 1


class Trace(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops, self.bad = 0, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tensors = [x for x in tree_leaves((args, kwargs, out)) if isinstance(x, torch.Tensor)]
        self.ops += 1
        if any(x.device.type != "cuda" for x in tensors):
            self.bad.append(str(func))
        return out


@pytest.fixture(params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def dtype(request):
    return request.param


@pytest.fixture(params=MODELS)
def engine(request, dtype, monkeypatch):
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    with FakeTensorMode(), torch.no_grad():
        model = MODELS[request.param]().eval()
        for module in model.modules():
            for name, p in module._parameters.items():
                if p is not None:
                    fake = torch.empty(p.shape, dtype=dtype, device="cuda")
                    module._parameters[name] = torch.nn.Parameter(fake, requires_grad=False)
            for name, b in module._buffers.items():
                if b is not None:
                    module._buffers[name] = torch.empty(b.shape, dtype=b.dtype, device="cuda")
        yield Engine(model, 64, slots=8, max_tokens=80, backend=FakeCuda, graphs=True)


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_a_decode_step_stays_on_the_gpu(engine, sampled):
    engine._decode_body(8, sampled)  # caches fill outside a capture, as in the engine
    with Trace() as trace:
        engine._decode_body(8, sampled)
    assert trace.ops > 100 and not trace.bad
    assert engine.backend.work["launches"] == 2 * N_LAYERS


def test_the_trace_notices_a_wait_and_a_cpu_tensor(engine, monkeypatch):
    real = engine._choose
    monkeypatch.setattr(engine, "_choose", lambda x, sampled: real(x, sampled) + int(x.max().item() > 0))
    with pytest.raises(DataDependentOutputException):  # a fake tensor has no value to wait for
        engine._decode_body(8, False)
    monkeypatch.setattr(engine, "_choose", lambda x, sampled: real(x, sampled) + torch.ones(()))
    with Trace() as trace:
        engine._decode_body(8, False)
    assert trace.bad


def test_the_rest_of_a_step_uses_one_device(engine):
    """Prefill, copy-on-write, swap and uploads. torch raises when devices are mixed."""
    b = engine.backend
    engine._run_prefill(0, 0, [1] * 40, False)
    engine._run_prefill(0, 40, [1] * 24, True)
    b.copy_pages([1, 2], [3, 4])
    b.write_pages(list(range(20)), b.read_pages(list(range(20))))
    b.poison([1])
    b.update({0: 1, 5: 2})
    assert b.work["launches"] == 3 * N_LAYERS, "two chunks stored, one past read back"
