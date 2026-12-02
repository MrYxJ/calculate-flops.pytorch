import importlib
import importlib.util
import sys
import types

import pytest


def _ensure_missing_deps(monkeypatch):
    if importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = type("Tensor", (), {})
        torch_mod.is_tensor = lambda obj: isinstance(obj, torch_mod.Tensor)
        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = type("Module", (), {})
        for cls_name in ("RNN", "GRU", "LSTM", "RNNCell", "LSTMCell", "GRUCell"):
            setattr(nn_mod, cls_name, type(cls_name, (), {}))
        f_mod = types.ModuleType("torch.nn.functional")
        for fn_name in (
            "linear",
            "conv1d",
            "conv2d",
            "conv3d",
            "conv_transpose1d",
            "conv_transpose2d",
            "conv_transpose3d",
            "relu",
            "prelu",
            "elu",
            "leaky_relu",
            "relu6",
            "silu",
            "gelu",
            "batch_norm",
            "layer_norm",
            "instance_norm",
            "group_norm",
            "avg_pool1d",
            "avg_pool2d",
            "avg_pool3d",
            "max_pool1d",
            "max_pool2d",
            "max_pool3d",
            "adaptive_avg_pool1d",
            "adaptive_avg_pool2d",
            "adaptive_avg_pool3d",
            "adaptive_max_pool1d",
            "adaptive_max_pool2d",
            "adaptive_max_pool3d",
            "upsample",
            "interpolate",
            "softmax",
            "embedding",
        ):
            setattr(f_mod, fn_name, lambda *a, **k: None)
        torch_mod.nn = nn_mod
        nn_mod.functional = f_mod
        for op_name in ("matmul", "addmm", "mul", "add", "einsum", "baddbmm"):
            setattr(torch_mod, op_name, lambda *a, **k: None)
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", f_mod)

    if importlib.util.find_spec("transformers") is None:
        transformers_mod = types.ModuleType("transformers")
        transformers_mod.AutoTokenizer = type("AutoTokenizer", (), {})
        transformers_mod.AutoConfig = type("AutoConfig", (), {})
        transformers_mod.AutoModel = type("AutoModel", (), {})
        monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

    if importlib.util.find_spec("huggingface_hub") is None:
        hf_hub_mod = types.ModuleType("huggingface_hub")
        hf_hub_mod.model_info = lambda *a, **k: None
        hf_utils_mod = types.ModuleType("huggingface_hub.utils")
        hf_utils_mod.GatedRepoError = type("GatedRepoError", (Exception,), {})
        hf_utils_mod.RepositoryNotFoundError = type(
            "RepositoryNotFoundError", (Exception,), {}
        )
        monkeypatch.setitem(sys.modules, "huggingface_hub", hf_hub_mod)
        monkeypatch.setitem(sys.modules, "huggingface_hub.utils", hf_utils_mod)

    if importlib.util.find_spec("accelerate") is None:
        accel_mod = types.ModuleType("accelerate")
        accel_mod.init_empty_weights = lambda *a, **k: None
        accel_utils_mod = types.ModuleType("accelerate.utils")
        accel_utils_mod.is_timm_available = lambda: False
        accel_utils_mod.is_transformers_available = lambda: False
        monkeypatch.setitem(sys.modules, "accelerate", accel_mod)
        monkeypatch.setitem(sys.modules, "accelerate.utils", accel_utils_mod)


class _DummyTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)


@pytest.mark.parametrize(
    "stride,padding,dilation",
    [
        ([2, 2], 1, 1),
        (1, [1, 1], 1),
        (1, 1, [1, 1]),
        ([2, 2], [1, 1], [1, 1]),
        ([2], [1], [1]),
    ],
)
def test_conv_flops_compute_accepts_list_params(
    monkeypatch, stride, padding, dilation
):
    _ensure_missing_deps(monkeypatch)
    pytorch_ops = importlib.import_module("calflops.pytorch_ops")

    x = _DummyTensor((1, 16, 32, 32))
    w = _DummyTensor((16, 1, 3, 3))
    bias = _DummyTensor((16,))

    def _as_tuple(val):
        if isinstance(val, list):
            return (val[0], val[0]) if len(val) == 1 else tuple(val)
        return val

    expected = pytorch_ops._conv_flops_compute(
        x,
        w,
        bias=bias,
        stride=_as_tuple(stride),
        padding=_as_tuple(padding),
        dilation=_as_tuple(dilation),
        groups=16,
    )
    actual = pytorch_ops._conv_flops_compute(
        x,
        w,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=16,
    )
    assert actual == expected


def test_conv_trans_flops_compute_accepts_list_params(monkeypatch):
    _ensure_missing_deps(monkeypatch)
    pytorch_ops = importlib.import_module("calflops.pytorch_ops")

    x = _DummyTensor((1, 8, 16, 16))
    w = _DummyTensor((8, 4, 3, 3))
    bias = _DummyTensor((4,))

    expected = pytorch_ops._conv_trans_flops_compute(
        x, w, bias=bias, stride=(2, 2), padding=(1, 1), dilation=(1, 1)
    )
    actual = pytorch_ops._conv_trans_flops_compute(
        x, w, bias=bias, stride=[2, 2], padding=[1, 1], dilation=[1, 1]
    )
    assert actual == expected
