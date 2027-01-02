"""Regression tests for the ergonomic tensor API (creation, scalar ops, autograd).

Run with:  cd python && python3 -m pytest tests/test_bindings.py -q
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("CML_LOG_LEVEL", "ERROR")

import numpy as np
import pytest

import cml


@pytest.fixture(autouse=True)
def _reset_between_tests():
    """Clear the IR graph and execution/buffer caches after each test."""
    yield
    cml.reset_graph()


def test_tensor_factory_from_nested_list():
    t = cml.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.shape == (2, 2)
    np.testing.assert_allclose(t.numpy(), [[1, 2], [3, 4]])


def test_tensor_constructor_accepts_data():
    t = cml.Tensor([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_allclose(t.numpy(), [[5, 6], [7, 8]])


def test_tensor_from_scalar_and_numpy():
    s = cml.tensor(3.0)
    assert s.shape == (1,)
    assert float(s.numpy()[0]) == 3.0
    a = cml.Tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    assert a.shape == (2, 3)


def test_tensor_tensor_ops():
    a = cml.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = cml.tensor([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_allclose((a + b).numpy(), [[6, 8], [10, 12]])
    np.testing.assert_allclose((a * b).numpy(), [[5, 12], [21, 32]])
    np.testing.assert_allclose((a @ b).numpy(), [[19, 22], [43, 50]])


@pytest.mark.parametrize(
    "expr, expected",
    [
        (lambda t: t + 1.0, [[2, 3], [4, 5]]),
        (lambda t: 1.0 + t, [[2, 3], [4, 5]]),
        (lambda t: t - 2.0, [[-1, 0], [1, 2]]),
        (lambda t: 10.0 - t, [[9, 8], [7, 6]]),
        (lambda t: t * 3.0, [[3, 6], [9, 12]]),
        (lambda t: t / 2.0, [[0.5, 1.0], [1.5, 2.0]]),
        (lambda t: 12.0 / t, [[12.0, 6.0], [4.0, 3.0]]),
    ],
)
def test_scalar_broadcast_ops(expr, expected):
    t = cml.tensor([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(expr(t).numpy(), expected, rtol=1e-5)


def test_scalar_op_returns_notimplemented_for_bad_type():
    t = cml.tensor([1.0, 2.0])
    with pytest.raises(TypeError):
        _ = t + "nope"


def test_autograd_through_scalar_ops():
    x = cml.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * 2.0 + 1.0).sum()
    cml.backward(y)
    g = cml.get_grad(x)
    assert g is not None
    np.testing.assert_allclose(g.numpy(), [2.0, 2.0, 2.0])


def test_autograd_square():
    x = cml.tensor([3.0], requires_grad=True)
    y = x * x
    cml.backward(y)
    np.testing.assert_allclose(cml.get_grad(x).numpy(), [6.0])


def test_numpy_roundtrip_preserves_shape_and_values():
    arr = np.random.randn(4, 5).astype(np.float32)
    t = cml.tensor(arr)
    assert t.shape == (4, 5)
    np.testing.assert_allclose(t.numpy(), arr, rtol=1e-6)


def test_nn_forward_and_optimizer_construct():
    """The nn wrappers pass concrete layer handles where the C API wants Module*;
    these used to raise a CFFI TypeError. Verify forward + optimizer build work."""
    import cml.nn as nn
    import cml.optim as optim

    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = cml.tensor(np.random.randn(6, 4).astype(np.float32))
    out = model(x)
    assert out.shape == (6, 2)
    opt = optim.Adam(model, lr=1e-3)
    assert opt is not None


def test_single_model_training_converges():
    """A hand-written training loop must converge - previously the autograd graph
    accumulated on the reused parameters and the loss diverged/hung. backward()
    now detaches the loss and step() resets the per-step graph automatically."""
    import cml.nn as nn
    import cml.optim as optim

    N = 20
    x = (np.arange(N) / (N - 1) * 2 - 1).astype(np.float32).reshape(N, 1)
    y = (2 * x + 1).astype(np.float32)
    X, Y = cml.tensor(x), cml.tensor(y)
    lin = nn.Linear(1, 1)
    lin.train(True)
    opt = optim.SGD(lin, lr=0.05)
    lv = None
    for _ in range(400):
        opt.zero_grad()
        loss = cml.mse_loss(lin(X), Y)
        cml.backward(loss)
        opt.step()
        lv = float(np.asarray(loss.numpy()).reshape(-1)[0])
    assert lv is not None and lv < 0.01, f"did not converge: {lv}"


def test_multiple_models_with_reset_graph():
    """Training several models in one process works when reset_graph() is called
    between them (drops the shape-keyed plan cache from the previous model)."""
    import cml.nn as nn
    import cml.optim as optim

    np.random.seed(0)
    N = 24
    x = np.random.randn(N, 3).astype(np.float32)
    y = (x @ np.array([1.0, -2.0, 0.5], np.float32) + 0.3).reshape(N, 1).astype(np.float32)
    X, Y = cml.tensor(x), cml.tensor(y)

    finals = []
    for _ in range(3):
        m = nn.Linear(3, 1)
        opt = optim.SGD(m, lr=0.1)
        lv = None
        for _ in range(300):
            opt.zero_grad()
            loss = cml.mse_loss(m(X), Y)
            cml.backward(loss)
            opt.step()
            lv = float(np.asarray(loss.numpy()).reshape(-1)[0])
        finals.append(lv)
        del m, opt, loss
        cml.reset_graph()

    assert all(f < 0.05 for f in finals), f"a model did not converge: {finals}"


def test_cross_entropy_gradient_matches_analytic():
    """The logits gradient of cross_entropy is (softmax - onehot) averaged over the batch."""
    np.random.seed(0)
    logits = cml.tensor(np.random.randn(5, 4).astype(np.float32), requires_grad=True)
    labels = cml.tensor(np.array([0, 3, 1, 2, 0], np.float32))
    loss = cml.cross_entropy_loss(logits, labels)
    cml.backward(loss)
    g = cml.get_grad(logits)
    assert g is not None, "cross_entropy produced no gradient for the logits"
    raw = logits.numpy()
    sm = np.exp(raw - raw.max(1, keepdims=True))
    sm /= sm.sum(1, keepdims=True)
    onehot = np.eye(4)[[0, 3, 1, 2, 0]]
    expected = (sm - onehot) / 5
    np.testing.assert_allclose(np.asarray(g.numpy()), expected, atol=1e-4)
    del loss, g
    cml.reset_graph()


def test_bce_training_converges():
    """A binary-classification training loop with bce_loss must converge (a
    non-softmax loss path that trains reliably under the per-step graph reset)."""
    import cml.nn as nn
    import cml.optim as optim

    np.random.seed(0)
    N = 40
    X = np.random.randn(N, 4).astype(np.float32)
    Y = (np.random.rand(N, 1) > 0.5).astype(np.float32)
    Xt, Yt = cml.tensor(X), cml.tensor(Y)
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
    m.set_training(True)
    opt = optim.Adam(m, lr=0.02)
    first = last = None
    for _ in range(25):
        opt.zero_grad()
        loss = cml.bce_loss(m(Xt), Yt)
        cml.backward(loss)
        opt.step()
        last = float(np.asarray(loss.numpy()).reshape(-1)[0])
        if first is None:
            first = last
    assert last < first, f"bce did not decrease: {first} -> {last}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_torch_reductions_use_torch_dim_semantics():
    from cml.torch import tensor as ct

    x = cml.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(ct.sum(x, -1).numpy(), [6.0, 15.0])
    np.testing.assert_allclose(ct.mean(x, -2).numpy(), [2.5, 3.5, 4.5])
    np.testing.assert_allclose(ct.max(x, 1, keepdim=True).numpy(), [[3.0], [6.0]])
    assert ct.sum(x).numpy().sum() == pytest.approx(21.0)
    with pytest.raises(IndexError):
        ct.sum(x, 2)


def _run_script(script, **env):
    """Last word printed by Python source run in a child process with the same import path."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": path, **env})
    assert run.returncode == 0, run.stderr[-500:]
    return run.stdout.split()[-1]


_GROWTH_SCRIPT = """
import os, sys
import numpy as np
import cml
from cml.nn import *

def resident_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20

layer = {layer}
x = cml.Tensor(np.random.default_rng(0).random({shape}, dtype=np.float32))
for _ in range(40):
    layer(x).numpy()
before = resident_mb()
for _ in range(40):
    layer(x).numpy()
print(resident_mb() - before)
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/statm"), reason="needs /proc")
@pytest.mark.parametrize("layer, shape", [
    ("LSTM(64, 64)", (32, 64, 64)),
    ("Upsample(scale_factor=2)", (8, 16, 32, 32)),
    ("BatchNorm2d(16)", (8, 16, 32, 32)),
    ("GroupNorm(4, 16)", (8, 16, 32, 32)),
    ("Sequential(PixelShuffle(2), ReLU(), Dropout(0.5))", (8, 16, 32, 32)),
    ("lambda x: x > 0.5", (512, 1024)),
    ("lambda x: x // 0.5", (512, 1024)),
    ("lambda x: x.topk(8, 1)[1]", (512, 1024)),
    ("lambda x: [x.gelu().numpy() for _ in range(100)] and x", (4, 4)),
])
def test_repeated_forward_does_not_grow_memory(layer, shape):
    """Results built on the way to an output are freed without a graph reset."""
    assert float(_run_script(_GROWTH_SCRIPT.format(layer=layer, shape=shape))) < 8


def test_module_results_shared_with_the_caller_survive():
    """A result the caller also builds stays valid after the layer's own copy is retired."""
    norm = cml.nn.BatchNorm2d(4)
    x = cml.Tensor(np.random.default_rng(1).random((2, 4, 8, 8), dtype=np.float32))
    flat = x.reshape(2, 4, 64)
    outs = [norm(x) for _ in range(20)]
    first = outs[0].numpy()
    for out in outs[1:]:
        np.testing.assert_array_equal(out.numpy(), first)
    np.testing.assert_array_equal(flat.numpy(), x.numpy().reshape(2, 4, 64))


def test_optimizer_and_scheduler_keep_their_targets_alive():
    """Freeing the caller's model used to leave the optimizer with dangling parameters."""
    script = """
import gc
import numpy as np
import cml, cml.nn as nn, cml.optim as optim
for kind in (optim.SGD, optim.Adam, optim.RMSprop):
    opt = kind(nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)))
    gc.collect()
    [cml.Tensor(np.ones((64, 64), np.float32)).numpy() for _ in range(50)]
    opt.zero_grad(); opt.step(); opt.zero_grad()
for _ in range(50):
    warm = optim.WarmupLR(optim.StepLR(optim.SGD(nn.Linear(3, 3), lr=0.5), 2), 3)
    rates = [warm.step() for _ in range(6)]
    del warm
    gc.collect()
print(rates[-1])
"""
    assert float(_run_script(script, MALLOC_PERTURB_="165")) == pytest.approx(0.05)


@pytest.mark.parametrize("join", [cml.Tensor.cat, cml.Tensor.stack])
def test_join_accepts_the_rows_of_an_iterated_tensor(join):
    rows = np.arange(12, dtype=np.float32).reshape(4, 3)
    expect = rows.reshape(-1) if join is cml.Tensor.cat else rows
    np.testing.assert_array_equal(join(cml.Tensor(rows)).numpy(), expect)


def test_failed_op_stops_lending_results():
    """An op that raises must not leave later results marked as temporaries."""
    from cml._cml_lib import lib

    with pytest.raises(ValueError):
        cml.Tensor([[1.0, 2.0]]).topk("two")
    assert lib.tensor_lend_results(0) == 0


_DTYPES = [d for d in cml.core.DTYPE_TO_NUMPY if d < cml.core.DTYPE_COMPLEX64]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_abs_of_real_and_complex(dtype):
    values = np.array([0, 3, 7, 1], dtype=cml.core.DTYPE_TO_NUMPY[dtype])
    if not np.issubdtype(values.dtype, np.unsignedinteger) and values.dtype != bool:
        values = values * values.dtype.type(-1)
    out = cml.Tensor.from_numpy(values, dtype=dtype).abs()
    assert out.dtype == dtype
    np.testing.assert_array_equal(out.numpy(), np.abs(values))
    z = np.array([3 + 4j, -5j], dtype=np.complex64)
    out = cml.Tensor.from_numpy(z, dtype=cml.core.DTYPE_COMPLEX64).abs()
    np.testing.assert_allclose(out.numpy(), [5.0, 5.0])


def test_abs_gradient():
    x = cml.Tensor([-2.0, 0.0, 3.0], requires_grad=True)
    x.abs().sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [-1.0, 0.0, 1.0])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scalar", [2, True, 2.5])
def test_scalar_operand_promotion(dtype, scalar):
    """A scalar takes the tensor's dtype; a float widens all but float32/64 to float32."""
    keeps = not isinstance(scalar, float) or dtype in (cml.core.DTYPE_FLOAT32, cml.core.DTYPE_FLOAT64)
    want = dtype if keeps else cml.core.DTYPE_FLOAT32
    x = cml.Tensor.from_numpy(np.ones(3), dtype=dtype)
    for out in (x + scalar, scalar + x, x * scalar, x - scalar, scalar - x):
        assert out.dtype == want
    npt = cml.core.DTYPE_TO_NUMPY[want]
    np.testing.assert_array_equal((x * scalar).numpy(), np.ones(3, npt) * npt(scalar))


def test_scalar_out_of_range_raises():
    x = cml.Tensor.from_numpy(np.ones(3), dtype=cml.core.DTYPE_INT8)
    with pytest.raises(OverflowError):
        x + 200
    with pytest.raises(OverflowError):
        x + 2**70


def test_equal_scalar_ops_do_not_alias():
    x = cml.Tensor(np.ones((2, 2), np.float32))
    a, b = x * 2, x * 2
    a[0, 0] = 5.0
    np.testing.assert_array_equal(b.numpy(), np.full((2, 2), 2.0))


def test_row_slices_share_until_written():
    a = np.arange(256 * 32, dtype=np.float32).reshape(256, 32)
    x = cml.Tensor(a)
    s = x[64:192]
    np.testing.assert_array_equal(s.numpy(), a[64:192])
    assert not s._tensor.owns_data
    nested = s[8:80].reshape(36, 64)
    np.testing.assert_array_equal(nested.numpy(), a[72:144].reshape(36, 64))

    x[100, 3] = -1.0
    x.add_(cml.Tensor([1.0]))
    s[0, 0] = -2.0
    want = a[64:192].copy()
    want[0, 0] = -2.0
    np.testing.assert_array_equal(s.numpy(), want)
    np.testing.assert_array_equal((s * 2.0).numpy(), want * 2)
    np.testing.assert_array_equal(nested.numpy(), a[72:144].reshape(36, 64))
    base = a.copy()
    base[100, 3] = -1.0
    np.testing.assert_array_equal(x.numpy(), base + 1)

    kept = x[10:200]
    kept.numpy()
    del x
    np.testing.assert_array_equal(kept.numpy(), (base + 1)[10:200])


def test_fused_reader_sees_the_slice_not_the_written_base():
    a = np.arange(200 * 24, dtype=np.float32).reshape(200, 24)
    x = cml.Tensor(a)
    s = x[:, 1:23]
    s.numpy()
    x[5, 5] = -1000.0
    np.testing.assert_array_equal((s * s + 1.0).numpy(), a[:, 1:23] ** 2 + 1)


@pytest.mark.parametrize("idx", [
    np.s_[2:5], np.s_[:, 1:3], np.s_[1:4, :, 2], np.s_[-1, 1:], np.s_[..., 0], np.s_[:, :, 1:3],
    np.s_[3:1], np.s_[:, ::2], np.s_[:, ::-1, 1:], np.s_[None, 1:3], np.s_[1:3, None, 2],
    np.s_[:, [0, 2]], np.s_[np.int64(2), :, 1:], np.s_[:], np.s_[..., None],
])
def test_basic_indexing_matches_numpy(idx):
    a = np.arange(6 * 5 * 4, dtype=np.float32).reshape(6, 5, 4)
    got = cml.Tensor(a)[idx].numpy()
    assert got.shape == a[idx].shape
    np.testing.assert_array_equal(got, a[idx])


@pytest.mark.parametrize("dtype", [cml.DTYPE_FLOAT32, cml.DTYPE_FLOAT64, cml.DTYPE_INT64])
def test_row_assignment_matches_numpy(dtype):
    np_dtype = cml.Tensor.zeros([1], dtype=dtype).numpy().dtype
    a = np.arange(12).reshape(3, 4).astype(np_dtype)
    t = cml.Tensor.from_numpy(a, dtype=dtype).transpose(0, 1)
    want = a.T.copy()
    t[0] = 7
    want[0] = 7
    t[1] = t[2]
    want[1] = want[2]
    t[2] = cml.Tensor.from_numpy(a[:, 1].astype(np.float32))
    want[2] = a[:, 1]
    t[3] = cml.Tensor.from_numpy(a[:1, 0], dtype=dtype)
    want[3] = a[0, 0]
    np.testing.assert_array_equal(t.numpy(), want)


@pytest.mark.parametrize("value", [1.0, cml.Tensor.zeros([0])])
def test_empty_row_assignment_is_a_no_op(value):
    t = cml.Tensor.zeros([3, 0])
    t[0] = value
    assert t.shape == (3, 0)


@pytest.mark.parametrize("size", [2, 5])
def test_row_assignment_size_mismatch_raises(size):
    t = cml.Tensor.zeros([2, 4])
    with pytest.raises(ValueError):
        t[0] = cml.Tensor.ones([size])
    np.testing.assert_array_equal(t.numpy(), np.zeros((2, 4)))


@pytest.mark.parametrize("idx", [
    ([0, 3, 3], [1, 2, 2]), ([[0], [1]], [1, -1, 2]), (slice(None), [0, 4], [1, 3]),
    ([1, 2], slice(None), [0, 3]), (1, slice(None), [0, 1, 1]), ([2, 0], 1),
    (np.array([True, False, True, False]), [0, 1]), (None, [0, 1], [1, 0]),
    (np.array([], np.int64), np.array([], np.int64)),
    ([[0, 1]], -1), ([[1], [0]], slice(1, None)), (slice(None), 0, np.array([True, False, True, True])),
    (np.zeros(4, bool),), (Ellipsis, np.eye(5, 4, dtype=bool)), ([0, 1], Ellipsis, [1, 2]),
    (0, np.eye(5, 4, dtype=bool)),
])
def test_integer_array_indexing_matches_numpy(idx):
    a = np.arange(4 * 5 * 4, dtype=np.float32).reshape(4, 5, 4)
    x = cml.Tensor.from_numpy(a, requires_grad=True)
    y = x[idx]
    assert y.shape == a[idx].shape
    np.testing.assert_array_equal(y.numpy(), a[idx])
    if y.numel:
        y.sum().backward()
        want = np.zeros_like(a)
        np.add.at(want, idx, 1.0)
        np.testing.assert_array_equal(x.grad.numpy(), want)


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "argmax", "argmin"])
def test_negative_dim_is_an_axis_not_all(name):
    x = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    t = cml.Tensor.from_numpy(x)
    ref = {"max": np.max, "min": np.min}.get(name, getattr(np, name, None))
    np.testing.assert_allclose(getattr(t, name)(-1).numpy(), ref(x, axis=-1))
    np.testing.assert_allclose(getattr(t, name)(-2).numpy(), ref(x, axis=-2))
    np.testing.assert_allclose(getattr(t, name)().numpy().reshape(()), ref(x))
    with pytest.raises(IndexError):
        getattr(t, name)(2)


def test_element_write_does_not_change_pending_reader():
    x = cml.ones([2, 2])
    y = x * 2
    x[0, 0] = 5
    np.testing.assert_array_equal(y.numpy(), np.full((2, 2), 2.0, dtype=np.float32))
    assert float(x.numpy()[0, 0]) == 5.0
    z = x * 2
    assert float(z.numpy()[0, 0]) == 10.0


def test_row_write_does_not_change_pending_reader():
    x = cml.ones([2, 2])
    y = x * 2
    x[0] = 5
    np.testing.assert_array_equal(y.numpy()[0], [2.0, 2.0])
    np.testing.assert_array_equal(x.numpy()[0], [5.0, 5.0])


def test_view_alias_write_does_not_change_pending_reader():
    x = cml.ones([2, 2])
    x.numpy()
    v = x.reshape([4])
    v.numpy()
    y = x * 2
    v[0] = 5
    assert float(y.numpy()[0, 0]) == 2.0
    assert float(x.numpy()[0, 0]) == 5.0


def test_several_pending_readers_see_old_values():
    x = cml.ones([2, 2])
    y = x * 2
    z = x * 3
    x[0, 0] = 5
    assert float(y.numpy()[0, 0]) == 2.0
    assert float(z.numpy()[0, 0]) == 3.0


def test_chained_graph_sees_old_values_after_write():
    x = cml.ones([2, 2])
    y = x * 2
    z = y + 2
    x[0, 0] = 5
    assert float(z.numpy()[0, 0]) == 4.0


def test_write_with_no_pending_reader_stays_visible():
    x = cml.ones([2, 2])
    x[0, 0] = 5
    y = x * 2
    assert float(y.numpy()[0, 0]) == 10.0


def test_autograd_after_write_uses_old_forward_value():
    x = cml.ones([2, 2])
    x.requires_grad = True
    y = x * 2
    x[0, 0] = 5
    assert float(y.numpy()[0, 0]) == 2.0
    y.sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), np.full((2, 2), 2.0, dtype=np.float32))


def test_log_softmax_keeps_finite_values_far_from_the_max():
    x = np.array([[0.0, 200.0, -200.0]], dtype=np.float32)
    out = cml.Tensor.from_numpy(x).log_softmax(-1).numpy()
    np.testing.assert_allclose(out, [[-200.0, 0.0, -400.0]], atol=1e-4)
