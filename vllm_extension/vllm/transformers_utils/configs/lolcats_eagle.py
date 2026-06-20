# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import AutoConfig, PretrainedConfig

from vllm.transformers_utils.configs.eagle import EAGLEConfig


class LolcatsEagleConfig(EAGLEConfig):
    """Config wrapper for a custom lolcats-backed EAGLE drafter.

    It subclasses `EAGLEConfig` so vLLM's speculative config logic treats it as
    an already-wrapped EAGLE checkpoint and does not overwrite the architecture
    name during method detection.
    """

    model_type = "lolcats_eagle"

    def __init__(
        self,
        model: PretrainedConfig | dict | None = None,
        truncated_vocab_size: int | None = None,
        method: str | None = "eagle",
        attention_type: str = "lolcats_llama_window_sw",
        state_chunk_len: int = 512,
        use_prefusion_norm: bool = True,
        use_final_norm: bool = False,
        **kwargs,
    ):
        if method not in (None, "eagle"):
            raise ValueError(
                "LolcatsEagleConfig currently only provides a minimal EAGLE-1/"
                "EAGLE-2 drafter skeleton. Eagle3 needs auxiliary hidden-state "
                "plumbing and should be added as a separate follow-up."
            )
        super().__init__(
            model=model,
            truncated_vocab_size=truncated_vocab_size,
            method=method,
            **kwargs,
        )

        self.attention_type = attention_type
        self.state_chunk_len = state_chunk_len
        self.lolcats_prefusion_norm = use_prefusion_norm
        self.lolcats_final_norm = use_final_norm

        if self.model is not None:
            self.architectures = [
                self._map_architecture_name(arch)
                for arch in self.model.architectures
            ]

    @staticmethod
    def _map_architecture_name(arch: str) -> str:
        if arch.startswith("Lolcats"):
            return arch
        if arch == "Qwen2ForCausalLM":
            return "LolcatsEagleQwen2ForCausalLM"
        if arch == "MistralForCausalLM":
            return "LolcatsEagleMistralForCausalLM"
        return f"LolcatsEagle{arch}"


AutoConfig.register("lolcats_eagle", LolcatsEagleConfig)
