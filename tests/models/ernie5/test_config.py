# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.transformers_utils.configs.ernie5 import Ernie5_5Config
from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios


def test_ernie5_5_dsa_layers_use_hybrid_mla_dims():
    """DSA layers (``compress_ratios <= 0``) must not read the HCA dims."""
    config = Ernie5_5Config(
        num_hidden_layers=3,
        compress_ratios=[128, -2, 128, -2],
        hybrid_mla_qk_nope_head_dim=192,
        hybrid_mla_v_head_dim=256,
    )

    assert [config.is_dsa_layer(i) for i in range(4)] == [False, True, False, True]
    assert get_compress_ratios(config) == [128, -2, 128, -2]
    assert [config.compress_rates.get(t, 0) for t in config.layer_types] == [
        128,
        0,
        128,
    ]
    assert (config.mla_qk_nope_head_dim, config.qk_nope_head_dim) == (192, 448)
    assert config.mla_v_head_dim == 256
    assert config.rope_parameters["rope_type"] == "default"
    assert config.head_dtype == "float32"
