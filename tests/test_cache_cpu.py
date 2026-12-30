"""PagedKVCache logic on the CPU: the real allocator and cache, with stand-ins for the kernels.

The models are tiny and randomly initialised, so nothing is downloaded. Logits are compared with
``DynamicCache`` for exact equality, as in the GPU tests.
"""

from __future__ import annotations

import gc

import pytest
import torch

pytest.importorskip("_pageforge")

from tests import cpu_kernels  # noqa: E402

N_LAYERS = 4


@pytest.fixture(autouse=True)
def _cpu_kernels(monkeypatch):
    cpu_kernels.install(monkeypatch)


def _gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    return GPT2LMHeadModel(GPT2Config(vocab_size=97, n_positions=128, n_embd=32, n_layer=N_LAYERS, n_head=4))


def _llama():  # grouped-query attention: 4 query heads, 2 KV heads
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    )


def _qwen3():  # like Llama, plus norms on the queries and keys, and a head_dim of its own
    from transformers import Qwen3Config, Qwen3ForCausalLM

    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
        )
    )


MODELS = {"gpt2": _gpt2, "llama": _llama, "qwen3": _qwen3}


@pytest.fixture(scope="module", params=MODELS.values(), ids=MODELS)
def model(request):
    torch.manual_seed(0)
    return request.param().eval()


@pytest.fixture(params=[False, True], ids=["per_layer", "fused"])
def fused(request):
    return request.param


def _pool(model, n_pages=64, page_size=4):
    from pageforge.pool import PagedPool

    return PagedPool.for_model(model.config, n_pages, page_size, dtype=torch.float32, device="cpu")


def _prompt(seed: int, n: int = 7) -> torch.Tensor:
    return torch.randint(0, 97, (1, n), generator=torch.Generator().manual_seed(seed))


def _step(model, cache, x):
    with torch.no_grad():
        return model(x, past_key_values=cache, use_cache=True).logits[0, -1]


def _greedy(model, ids, cache, steps):
    logits, x = [], ids
    for _ in range(steps):
        logits.append(_step(model, cache, x))
        x = logits[-1].argmax().view(1, 1)
    return torch.stack(logits)


def _blocks(model):
    return model.transformer.h if hasattr(model, "transformer") else model.model.layers


class _Injected(Exception):
    pass


def _fail_once_after(model, layer: int):
    """Make the forward pass raise once, straight after ``layer`` has run (and updated the cache)."""

    def hook(*_):
        handle.remove()
        raise _Injected(f"injected failure after layer {layer}")

    handle = _blocks(model)[layer].register_forward_hook(hook)


# -- defects of version 0.2 ---------------------------------------------------------------------------------------


def test_two_caches_on_one_pool_never_alias(model):
    """`PagedKVCache(pool, seq_id=0)` then `PagedKVCache(pool)` used to give both caches id 0 and the same page."""
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    pool = _pool(model)
    try:
        a = PagedKVCache(pool, seq_id=0)
    except TypeError:  # fixed: ids are handed out by the pool, a caller cannot choose one
        a = PagedKVCache(pool)
    b = PagedKVCache(pool)
    ids_a, ids_b = _prompt(1), _prompt(2)
    ref_a = _greedy(model, ids_a, DynamicCache(), 2)
    first = _step(model, a, ids_a)
    _step(model, b, ids_b)
    second = _step(model, a, first.argmax().view(1, 1))
    assert torch.equal(ref_a, torch.stack([first, second])), "sequence A read sequence B's keys"
    assert not set(a.page_ids) & set(b.page_ids)
    assert a.seq_id != b.seq_id


@pytest.mark.parametrize("layer", range(N_LAYERS - 1))
@pytest.mark.parametrize("when", ["prefill", "decode"])
def test_retry_after_a_failed_forward_is_exact(model, fused, layer, when):
    """A forward that dies between layers must leave no trace: the retry and all later steps match DynamicCache."""
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    ids = _prompt(3)
    ref = _greedy(model, ids, DynamicCache(), 8)
    cache = PagedKVCache(_pool(model), fused_scatter=fused)
    got, x, lengths = [], ids, []
    for step in range(8):
        if step == (0 if when == "prefill" else 3):
            lengths.append(cache.get_seq_length())
            _fail_once_after(model, layer)
            with pytest.raises(_Injected):
                _step(model, cache, x)
            lengths.append(cache.get_seq_length())
        got.append(_step(model, cache, x))
        x = got[-1].argmax().view(1, 1)
    assert torch.equal(ref, torch.stack(got)), "the retry returned normally with different logits"
    assert cache.get_seq_length() == ids.shape[1] + 7
    assert lengths[0] == lengths[1], "the failed forward advanced the cache"


def test_dropping_a_cache_without_free_returns_its_pages(model):
    from pageforge.cache import PagedKVCache

    pool = _pool(model)
    cache = PagedKVCache(pool)
    _greedy(model, _prompt(4), cache, 3)
    assert pool.used_pages() > 0
    del cache
    gc.collect()
    assert pool.used_pages() == 0
    pool.allocator.check_invariants()


# -- behaviour ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("page_size", [1, 3, 4, 16])
def test_logits_match_dynamic_cache(model, fused, page_size):
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    ids = _prompt(5)
    ref = _greedy(model, ids, DynamicCache(), 20)
    cache = PagedKVCache(_pool(model, page_size=page_size), fused_scatter=fused)
    assert torch.equal(ref, _greedy(model, ids, cache, 20))
    assert len(cache.page_ids) == -(-cache.get_seq_length() // page_size)


def test_a_caller_cannot_choose_the_sequence_id(model):
    from pageforge.cache import PagedKVCache

    with pytest.raises(TypeError):
        PagedKVCache(_pool(model), seq_id=0)


@pytest.mark.parametrize("where", ["last_layer", "lm_head"])
def test_step_context_covers_failures_after_the_last_cache_update(model, fused, where):
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    ids = _prompt(6)
    ref = _greedy(model, ids, DynamicCache(), 5)
    cache = PagedKVCache(_pool(model), fused_scatter=fused)
    got, x = [], ids
    for step in range(5):
        if step == 2:
            block = _blocks(model)[-1] if where == "last_layer" else model.lm_head

            def hook(*_):
                handle.remove()
                raise _Injected

            handle = block.register_forward_hook(hook)
            with pytest.raises(_Injected), cache.step():
                _step(model, cache, x)
        with cache.step():
            got.append(_step(model, cache, x))
        x = got[-1].argmax().view(1, 1)
    assert torch.equal(ref, torch.stack(got))


def test_dropping_a_cache_frees_it_without_waiting_for_gc(model):
    from pageforge.cache import PagedKVCache

    pool = _pool(model)
    cache = PagedKVCache(pool)
    _step(model, cache, _prompt(4))
    gc.disable()
    try:
        del cache
        assert pool.used_pages() == 0
    finally:
        gc.enable()


def test_freed_pages_are_reused_and_a_freed_cache_is_dead(model):
    from pageforge.cache import PagedKVCache

    pool = _pool(model, n_pages=3)  # exactly what one 12-token sequence needs, so b can only run on a's pages
    a = PagedKVCache(pool)
    _greedy(model, _prompt(7), a, 6)
    held = a.page_ids
    assert len(held) == 3 and pool.free_pages() == 0
    assert a.free() == held
    assert a.free() == []  # idempotent
    b = PagedKVCache(pool)
    _greedy(model, _prompt(8), b, 6)
    assert sorted(b.page_ids) == sorted(held)
    with pytest.raises(RuntimeError, match="freed"):
        _step(model, a, _prompt(7))


def test_pool_exhaustion_raises_and_the_sequence_survives(model):
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    pool = _pool(model, n_pages=4)
    ids = _prompt(9)
    ref = _greedy(model, ids, DynamicCache(), 4)
    a, blocker = PagedKVCache(pool), PagedKVCache(pool)
    got = [_step(model, a, ids)]  # 2 pages, one free slot
    _step(model, blocker, _prompt(10))  # the other 2 pages
    got.append(_step(model, a, got[-1].argmax().view(1, 1)))
    x = got[-1].argmax().view(1, 1)
    with pytest.raises(MemoryError):
        _step(model, a, x)
    blocker.free()
    for _ in range(2):
        got.append(_step(model, a, x))
        x = got[-1].argmax().view(1, 1)
    assert torch.equal(ref, torch.stack(got))


def test_interleaved_sequences_do_not_interfere(model):
    from transformers import DynamicCache

    from pageforge.cache import PagedKVCache

    pool = _pool(model)
    ids = [_prompt(20 + i, n=5 + i) for i in range(4)]
    refs = [_greedy(model, i, DynamicCache(), 10) for i in ids]
    caches, xs, got = [PagedKVCache(pool) for _ in ids], list(ids), [[] for _ in ids]
    for _ in range(10):
        for j, cache in enumerate(caches):
            got[j].append(_step(model, cache, xs[j]))
            xs[j] = got[j][-1].argmax().view(1, 1)
    assert all(torch.equal(r, torch.stack(g)) for r, g in zip(refs, got))
    owned = [p for c in caches for p in c.page_ids]
    assert len(owned) == len(set(owned)) == pool.used_pages()


def test_every_model_family_takes_the_fused_scatter(model, monkeypatch):
    """GPU session 1 found that RoPE models had always fallen back to two launches per layer."""
    import pageforge.cache as cache_module
    from pageforge.cache import PagedKVCache

    per_layer = []
    monkeypatch.setattr(cache_module, "scatter_kv_layer", lambda *a: per_layer.append(a))
    cache = PagedKVCache(_pool(model))
    with torch.no_grad():
        for n_new in (7, 1):  # prefill, then one decode step
            model(_prompt(6, n_new), past_key_values=cache)
    assert not per_layer
