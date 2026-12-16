# SPDX-License-Identifier: Apache-2.0
"""MuseGlimmerForConditionalGeneration: the host SGLang builds for a Muse-Glimmer checkpoint (models/host.py). Text
only: it builds the decoder's graphs (models/muse_glimmer/graph.py) and reads none of the vision tower's weights, so a
launch takes --language-model-only, which makes SGLang refuse image and video input instead of processing it."""

import copy
import logging

from torch import nn

from sglang_neuron.models.host import ModelHost
from sglang_neuron.models.muse_glimmer.config import ARCHITECTURE, text_config
from sglang_neuron.models.muse_glimmer.graph import MuseGlimmerGraph
from sglang_neuron.models.transformer.config import check_bf16_launch, check_no_expert_parallel

logger = logging.getLogger(__name__)


def decoder_config(config):
    """The decoder's config object the runtime reads (layers, heads, layer_types, sliding_window): a Hugging Face
    config's text_config, carrying the checkpoint path the host loads from; SGLang's flat config as it is."""
    text = getattr(config, "text_config", None)
    if text is None:
        return config
    text = copy.copy(text)
    text._name_or_path = getattr(config, "_name_or_path", "") or getattr(text, "_name_or_path", "")
    for name in ("dtype", "torch_dtype"):
        if getattr(text, name, None) is None and getattr(config, name, None) is not None:
            setattr(text, name, getattr(config, name))
    return text


class MuseGlimmerForConditionalGeneration(ModelHost):
    name = "Muse-Glimmer"
    # the prefill attention is the graph's own (plain PyTorch), not the segmented kernel, and runs whole chunks
    segmented_prefill = False
    prefill_ladder = False
    # SGLANG_NEURON_MULTI_REQ_PREFILL: the prefill attention masks by the runtime's segment_ids, so one forward may carry
    # several fresh prompts back to back
    multi_request_prefill = True

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs):
        if not getattr(config, "language_model_only", False):
            raise ValueError(f"{ARCHITECTURE} on Neuron serves text only: launch with --language-model-only")
        super().__init__(decoder_config(config), quant_config, prefix, **kwargs)

    def check_launch(self, config) -> None:
        check_bf16_launch(config, self.name)
        check_no_expert_parallel(self.name)
        if getattr(config, "quantization_config", None):
            raise ValueError(f"{self.name}: the graphs serve bf16 checkpoints; this one is quantized")
        cfg = text_config(config)
        if cfg.tie_word_embeddings:
            raise ValueError(f"{self.name}: tied word embeddings are not served")
        logger.info("%s decoder: %s", self.name, cfg)

    def neuron_compiler_args(self, phase: str, default_args: list[str]) -> list[str]:
        """The platform's arguments, and with MUSE_GLIMMER_NEURON_MODEL_TYPE set (e.g. "transformer", what the vLLM
        Neuron port compiles the same graphs with) that model type in place of the platform's generic one: a list that
        names a model type keeps it (backend/stack.py). Unset: the platform's arguments as they are."""
        import os

        args = super().neuron_compiler_args(phase, default_args)
        model_type = os.environ.get("MUSE_GLIMMER_NEURON_MODEL_TYPE", "")
        if model_type:
            args = [a for a in args if not a.startswith("--model-type")] + [f"--model-type={model_type}"]
            logger.info("%s %s compiler arguments: %s", self.name, phase, args)
        # MUSE_GLIMMER_EXTRA_CC_ARGS (space-separated, the decode graph only): extra compiler arguments to A/B
        extra = os.environ.get("MUSE_GLIMMER_EXTRA_CC_ARGS", "").split()
        if extra and phase == "decode":
            args = args + extra
            logger.info("%s %s compiler arguments: %s", self.name, phase, args)
        # MUSE_GLIMMER_EXTRA_HLO_OPTS (space-separated, the decode graph only): extra hlo2tensorizer options, merged
        # into the one --internal-hlo2tensorizer-options argument (a second such argument would replace the first)
        hlo = os.environ.get("MUSE_GLIMMER_EXTRA_HLO_OPTS", "").split()
        if hlo and phase == "decode":
            from sglang_neuron.backend.stack import _HLO2TENSORIZER_ARG, with_hlo_options

            if any(a.startswith(_HLO2TENSORIZER_ARG) for a in args):
                args = with_hlo_options(args, add=tuple(hlo))
            else:
                args = args + [_HLO2TENSORIZER_ARG + " ".join(hlo)]
            logger.info("%s %s compiler arguments: %s", self.name, phase, args)
        # MUSE_GLIMMER_EXTRA_BACKEND_OPTS (space-separated, the decode graph only): extra backend options, appended
        # to the one --internal-backend-options argument (a second such argument would replace the first)
        backend = os.environ.get("MUSE_GLIMMER_EXTRA_BACKEND_OPTS", "").split()
        if backend and phase == "decode":
            key = "--internal-backend-options="
            if any(a.startswith(key) for a in args):
                args = [a + " " + " ".join(backend) if a.startswith(key) else a for a in args]
            else:
                args = args + [key + " ".join(backend)]
            logger.info("%s %s compiler arguments: %s", self.name, phase, args)
        return args

    def build_graph(self, phase: str, config) -> nn.Module:
        return MuseGlimmerGraph(text_config(config), phase)


EntryClass = [MuseGlimmerForConditionalGeneration]
