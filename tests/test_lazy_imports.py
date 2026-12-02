import importlib
import sys
import types

import pytest


def _ensure_torch_stub(monkeypatch):
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = type("Tensor", (), {})
    torch_mod.is_tensor = lambda obj: isinstance(obj, torch_mod.Tensor)

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = type("Module", (), {})
    for cls_name in ("RNN", "GRU", "LSTM", "RNNCell", "LSTMCell", "GRUCell"):
        setattr(nn_mod, cls_name, type(cls_name, (), {}))

    f_mod = types.ModuleType("torch.nn.functional")
    functional_names = (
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
    )
    for fn_name in functional_names:
        setattr(f_mod, fn_name, lambda *a, **k: None)

    torch_mod.nn = nn_mod
    nn_mod.functional = f_mod
    for op_name in ("matmul", "addmm", "mul", "add", "einsum", "baddbmm"):
        setattr(torch_mod, op_name, lambda *a, **k: None)

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", f_mod)


def _clear_calflops_modules(monkeypatch):
    for mod_name in list(sys.modules):
        if mod_name == "calflops" or mod_name.startswith("calflops."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)


def test_import_calculate_flops_without_hf_dependencies(monkeypatch):
    _ensure_torch_stub(monkeypatch)
    _clear_calflops_modules(monkeypatch)
    for optional_pkg in ("transformers", "huggingface_hub", "accelerate"):
        monkeypatch.setitem(sys.modules, optional_pkg, None)

    calflops = importlib.import_module("calflops")
    assert callable(calflops.calculate_flops)
    assert callable(calflops.generate_transformer_input)

    with pytest.raises(AttributeError):
        _ = calflops.non_existent_symbol


def test_lazy_hf_exports_available_when_deps_present(monkeypatch):
    _ensure_torch_stub(monkeypatch)
    _clear_calflops_modules(monkeypatch)

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = type("AutoTokenizer", (), {})
    transformers_mod.AutoConfig = type("AutoConfig", (), {})
    transformers_mod.AutoModel = type("AutoModel", (), {})

    hf_hub_mod = types.ModuleType("huggingface_hub")
    hf_hub_mod.model_info = lambda *a, **k: None
    hf_utils_mod = types.ModuleType("huggingface_hub.utils")
    hf_utils_mod.GatedRepoError = type("GatedRepoError", (Exception,), {})
    hf_utils_mod.RepositoryNotFoundError = type(
        "RepositoryNotFoundError", (Exception,), {}
    )

    accel_mod = types.ModuleType("accelerate")
    accel_mod.init_empty_weights = lambda *a, **k: None
    accel_utils_mod = types.ModuleType("accelerate.utils")
    accel_utils_mod.is_timm_available = lambda: False
    accel_utils_mod.is_transformers_available = lambda: False

    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_hub_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", hf_utils_mod)
    monkeypatch.setitem(sys.modules, "accelerate", accel_mod)
    monkeypatch.setitem(sys.modules, "accelerate.utils", accel_utils_mod)

    calflops = importlib.import_module("calflops")
    assert callable(calflops.calculate_flops_hf)
    assert callable(calflops.create_empty_model)
