def _move_inputs_to_model_if_needed(inputs: dict, model_ctx: dict) -> dict:
    import torch
    main_device = model_ctx.get("main_device")
    if main_device is None:
        if torch.cuda.is_available():
            main_device = torch.device("cuda:0")
        else:
            return inputs
    return {k: (v.to(main_device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def _end_ids(model, processor):
    """Every token id that ends a generation for this model: the generation config's eos ids and the
    tokenizer's eos id."""
    ids = set()
    for src in (getattr(model, "generation_config", None), getattr(model, "config", None)):
        eos = getattr(src, "eos_token_id", None) if src is not None else None
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple, set)):
            ids.update(int(e) for e in eos if e is not None)
    tok = getattr(processor, "tokenizer", processor)
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    return ids


def _note_generation(model_ctx, generated_ids, max_new_tokens):
    """Record, in model_ctx["last_generation"], how many tokens the call produced and whether it ended on its
    own (an end token, or fewer tokens than the budget) rather than at the budget. check_truncation uses it."""
    ids = [int(t) for t in generated_ids]
    ended = len(ids) < int(max_new_tokens) or (
        bool(ids) and ids[-1] in _end_ids(model_ctx["model"], model_ctx["processor"]))
    model_ctx["last_generation"] = {"tokens": len(ids), "ended": ended, "max_new_tokens": int(max_new_tokens)}
    return ended


def run_inference(
    image_path: str,
    prompt: str,
    model_ctx: dict,
    max_new_tokens: int = 50,
    do_sample: bool = False,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> tuple:
    """
    Run inference on a single image.

    Decoding is greedy by default (do_sample=False) so that repeated calls are
    reproducible; temperature and top_p only apply when do_sample=True.

    Returns:
        (raw_response: str, generated_token_count: int)

    Since 4.3.0 the call also records model_ctx["last_generation"] = {"tokens", "ended", "max_new_tokens"}:
    "ended" is True when the model stopped on its own (end token, or fewer tokens than the budget), False when
    the budget cut it. The return value is unchanged.
    """
    model_ctx.pop("last_generation", None)
    import requests
    from io import BytesIO
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import GenerationConfig

    model = model_ctx["model"]
    processor = model_ctx["processor"]
    backend = model_ctx["backend"]
    _ik = model_ctx.get("images_kwargs") or {}

    if isinstance(image_path, str) and image_path.startswith("http"):
        image = Image.open(BytesIO(requests.get(image_path).content)).convert("RGB")
    else:
        image = Image.open(image_path).convert("RGB")

    if backend == "llava":
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        prompt_string = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )

        inputs = processor(
            images=image,
            **_ik,
            text=prompt_string,
            return_tensors="pt",
        )

        inputs = _move_inputs_to_model_if_needed(inputs, model_ctx)

        output = model.generate(
            **inputs,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

        generated_token_count = len(output[0]) - len(inputs["input_ids"][0])
        _note_generation(model_ctx, output[0][len(inputs["input_ids"][0]):], max_new_tokens)

        raw = processor.decode(output[0], skip_special_tokens=True).strip()

        if "[/INST]" in raw:
            raw = raw.split("[/INST]")[-1].strip()

        if "ASSISTANT:" in raw:
            raw = raw.split("ASSISTANT:")[-1].strip()
        elif "Assistant:" in raw:
            raw = raw.split("Assistant:")[-1].strip()

        if "assistant" in raw.lower() and "user" in raw.lower():
            raw_lower = raw.lower()
            idx = raw_lower.rfind("assistant")
            if idx != -1:
                after_assistant = raw[idx + len("assistant"):].lstrip()
                if after_assistant:
                    raw = after_assistant

        return raw, generated_token_count

    if backend in ("internvl", "gemma4"):
        # InternVL3.5-HF and Gemma 4 use the standard Transformers pattern:
        # the chat template tokenizes directly (no separate processor call),
        # then the generated tokens are sliced off after the prompt and
        # decoded. Gemma 4 12B additionally wraps its output in thought-
        # channel tags, which are stripped below.
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **({"processor_kwargs": _ik} if _ik else {}),
        )

        inputs = _move_inputs_to_model_if_needed(dict(inputs), model_ctx)

        # Cast float inputs (pixel_values) to the model's compute dtype so
        # BF16/FP16 loads and 4-bit quantized loads both work.
        model_dtype = getattr(model, "dtype", None)
        if model_dtype is not None and model_dtype.is_floating_point:
            inputs = {
                k: (v.to(model_dtype)
                    if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in inputs.items()
            }

        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        output = model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        generated_ids = output[0][input_len:]
        generated_token_count = len(generated_ids)
        _note_generation(model_ctx, generated_ids, max_new_tokens)

        raw = processor.decode(generated_ids, skip_special_tokens=True).strip()

        if backend == "gemma4":
            # Gemma 4 models other than E2B/E4B emit a thought channel even
            # with thinking disabled (possibly empty). Keep only the text
            # after the last channel marker; harmless when markers are absent.
            import re as _re
            parts = _re.split(r"<\|?channel\|?>|<\|end\|?>", raw)
            raw = parts[-1].strip() if parts else raw
            # drop a leading "thought" label if the split left one behind
            if raw.lower().startswith("thought"):
                raw = raw[len("thought"):].lstrip(" :\n")

        return raw, generated_token_count

    if backend in ("qwen", "qwen3"):
        # Qwen2.5-VL and Qwen3-VL share the same inference pipeline:
        # chat template -> process_vision_info -> generate -> token trimming.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        inputs = _move_inputs_to_model_if_needed(inputs, model_ctx)

        gen_cfg = GenerationConfig.from_model_config(model.config)
        gen_cfg.do_sample = bool(do_sample)
        gen_cfg.max_new_tokens = int(max_new_tokens)

        if gen_cfg.do_sample:
            gen_cfg.temperature = float(temperature)
            gen_cfg.top_p = float(top_p)

        generated_ids = model.generate(
            **inputs,
            generation_config=gen_cfg,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        generated_token_count = len(generated_ids_trimmed[0])
        _note_generation(model_ctx, generated_ids_trimmed[0], max_new_tokens)

        raw = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        return raw, generated_token_count

    raise ValueError(
        f"Unknown backend='{backend}'. Expected 'llava', 'qwen', 'qwen3', 'internvl', or 'gemma4'."
    )
