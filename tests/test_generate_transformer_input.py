import importlib
import importlib.util
import sys
import types

import pytest


class _StubTensor:
    def __init__(self, data):
        self.data = data
        self.device = "cpu"
        rows = len(data)
        cols = len(data[0]) if rows > 0 and isinstance(data[0], list) else 0
        self.shape = (rows, cols)

    def to(self, device):
        self.device = device
        return self


def _ensure_missing_deps(monkeypatch):
    if importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = _StubTensor
        torch_mod.tensor = lambda data: _StubTensor(data)
        torch_mod.is_tensor = lambda obj: isinstance(obj, _StubTensor)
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


class _StrictPreTrainedTokenizer:
    """Mimics PreTrainedTokenizerBase.encode_plus forwarding unknown kwargs."""

    pad_token_id = 0

    def encode_plus(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        padding=False,
        truncation=None,
        max_length=None,
        **kwargs,
    ):
        truncation_strategy = truncation or "do_not_truncate"
        return self._encode_plus(
            text=text,
            add_special_tokens=add_special_tokens,
            truncation_strategy=truncation_strategy,
            max_length=max_length,
            **kwargs,
        )

    def _encode_plus(
        self,
        text,
        add_special_tokens=True,
        truncation_strategy="do_not_truncate",
        max_length=None,
        **kwargs,
    ):
        assert truncation_strategy in ("do_not_truncate", "longest_first")
        ids = [2] if add_special_tokens else []
        if max_length is not None:
            ids = ids[:max_length]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }


@pytest.mark.parametrize("input_shape", [(2, 16), (1, 1), None])
def test_generate_transformer_input_does_not_pass_truncation_strategy_twice(
    monkeypatch, input_shape
):
    _ensure_missing_deps(monkeypatch)
    utils = importlib.import_module("calflops.utils")

    tokenizer = _StrictPreTrainedTokenizer()
    outputs = utils.generate_transformer_input(
        model_tokenizer=tokenizer,
        input_shape=input_shape,
        device="cpu",
    )

    expected_shape = input_shape if input_shape is not None else (1, 128)
    assert tuple(outputs["input_ids"].shape) == expected_shape
    assert tuple(outputs["attention_mask"].shape) == expected_shape
