# !usr/bin/env python
# -*- coding:utf-8 -*-

'''
 Description  :
 Version      : 1.0
 Author       : MrYXJ
 Mail         : yxj2017@gmail.com
 Github       : https://github.com/MrYxJ
 Date         : 2023-08-19 10:27:55
 LastEditTime : 2023-09-05 15:31:43
 Copyright (C) 2023 mryxj. All rights reserved.
'''

from .flops_counter import calculate_flops

from .utils import generate_transformer_input
from .utils import number_to_string
from .utils import flops_to_string
from .utils import macs_to_string
from .utils import params_to_string
from .utils import bytes_to_string

__all__ = [
    "calculate_flops",
    "calculate_flops_hf",
    "generate_transformer_input",
    "number_to_string",
    "flops_to_string",
    "macs_to_string",
    "params_to_string",
    "bytes_to_string",
    "create_empty_model",
]


def __getattr__(name):
    """Lazily import Hugging Face helpers so optional dependencies are not required."""
    if name == "calculate_flops_hf":
        from .flops_counter_hf import calculate_flops_hf

        return calculate_flops_hf
    if name == "create_empty_model":
        from .estimate import create_empty_model

        return create_empty_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
