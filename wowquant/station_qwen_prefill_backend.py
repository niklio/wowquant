"""Qwen station profile that classifies dry frames without token generation."""

from __future__ import annotations

from copy import deepcopy
import math
import threading
from typing import TYPE_CHECKING

from wowquant.station_qwen_movement_backend import (
    AsyncQwenVisualWorker,
    MLXVLMBackend,
    visual_assessment_from_code,
)

if TYPE_CHECKING:
    from mlx.core import array
    from PIL import Image


_MODEL_LOAD_LOCK = threading.Lock()


def _build_station_backend(model_path: str) -> MLXVLMBackend:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm import utils

    with _MODEL_LOAD_LOCK:
        load = utils.load
        owner = threading.get_ident()
        visual_bundle = None

        def load_for_station(path, *args, **kwargs):
            nonlocal visual_bundle
            if threading.get_ident() != owner or path != model_path or args or kwargs:
                return load(path, *args, **kwargs)
            if visual_bundle is not None:
                bundle = visual_bundle
                visual_bundle = None
                return bundle

            model, processor = load(path)
            if model.config.model_type == "qwen3_vl":
                weights = dict(tree_flatten(model.parameters()))
                mx.eval(model.parameters())
                # Qwen inference reads the evaluated weights. The copied
                # module and tokenizer keep their caches and RoPE state local.
                visual_model = deepcopy(model, {id(weight): weight for weight in weights.values()})
                visual_processor = deepcopy(processor)
                visual_weights = dict(tree_flatten(visual_model.parameters()))
                if weights.keys() != visual_weights.keys() or any(
                    visual_weights[name] is not weight for name, weight in weights.items()
                ):
                    raise RuntimeError("Qwen vision model did not reuse checkpoint weights")
                visual_bundle = visual_model, visual_processor
            return model, processor

        # The previous station release is immutable. Reuse its constructors
        # and supply the second model only during this resident's startup.
        utils.load = load_for_station
        try:
            return MLXVLMBackend(model_path)
        finally:
            utils.load = load


def _dry_movement_logprobs(worker: AsyncQwenVisualWorker, image: Image.Image) -> array:
    from mlx_vlm import prepare_inputs
    from mlx_vlm.generate import should_add_special_tokens

    model = worker._model
    processor = worker._processor
    mx = worker._mx
    prepared = prepare_inputs(
        processor,
        images=[image],
        prompts=worker._visual_prompts[False],
        image_token_index=model.config.image_token_index,
        add_special_tokens=should_add_special_tokens(model.config.model_type, processor),
        return_tensors="mlx",
    )
    mask = prepared.pop("attention_mask")
    input_ids = prepared.pop("input_ids")
    pixels = prepared.pop("pixel_values")
    features = model.get_input_embeddings(input_ids, pixels, mask=mask, **prepared)
    feature_kwargs = {
        key: value for key, value in features.to_dict().items()
        if key != "inputs_embeds" and value is not None
    }

    language_model = model.language_model
    language_model._rope_deltas = None
    language_model._position_ids = None
    try:
        output, _cache = worker._staged_visual_task_forward(
            input_ids, features.inputs_embeds, feature_kwargs,
        )
        logits = worker._visual_logits_processors[False](
            input_ids.flatten(), output.logits[:, -1, :],
        )[0]
        return logits - mx.logsumexp(logits)
    finally:
        language_model._rope_deltas = None
        language_model._position_ids = None


def _assess_dry_movement(worker: AsyncQwenVisualWorker, image: Image.Image) -> tuple[str, float]:
    mx = worker._mx
    logprobs = _dry_movement_logprobs(worker, image)
    token = mx.argmax(logprobs)
    confidence = mx.exp(mx.take(logprobs, token))
    mx.eval(token, confidence)
    code = worker._visual_code_by_token_id.get(int(token.item()))
    assessment = visual_assessment_from_code(code, in_water=False)
    probability = float(confidence.item())
    if assessment is None or not math.isfinite(probability):
        return "uncertain", 0.0
    return assessment, probability


def create_backend(model_path: str) -> MLXVLMBackend:
    import mlx.core as mx

    # Bound idle GPU allocations in this dedicated resident process. The
    # prefill hot path no longer clears the allocator on every frame.
    mx.set_cache_limit(256 * 1024 * 1024)
    backend = _build_station_backend(model_path)
    worker = backend._visual_worker
    if worker is not None:
        reference_assess = worker._assess

        def assess(image: Image.Image, in_water: bool) -> tuple[str, float]:
            if in_water:
                return reference_assess(image, in_water)
            return _assess_dry_movement(worker, image)

        # Install before returning the backend to the resident request loop.
        worker._assess = assess
    return backend
