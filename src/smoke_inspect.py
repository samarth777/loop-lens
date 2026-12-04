"""Smoke test & architecture inspector for thinkingmachines/TML-d24-varloop-research."""

import inspect
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForMultimodalLM, AutoProcessor


MODEL_ID = "thinkingmachines/TML-d24-varloop-research"


def make_synthetic_counting_image() -> Image.Image:
    """Create a crisp 384x384 test image with 3 red circles and 2 blue squares."""
    img = Image.new("RGB", (384, 384), "white")
    draw = ImageDraw.Draw(img)
    # 3 red circles
    for cx, cy in [(80, 90), (200, 110), (310, 95)]:
        draw.ellipse((cx - 28, cy - 28, cx + 28, cy + 28), fill=(220, 40, 40), outline="black", width=2)
    # 2 blue squares
    for cx, cy in [(120, 260), (270, 270)]:
        draw.rectangle((cx - 28, cy - 28, cx + 28, cy + 28), fill=(40, 90, 220), outline="black", width=2)
    return img


def main() -> None:
    out_dir = Path("results/smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"CUDA available: {torch.cuda.is_available()}, device_count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}, VRAM={props.total_memory / 1e9:.1f} GB")

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print(f"Processor loaded in {time.time() - t0:.1f}s: {type(processor)}")

    t1 = time.time()
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        text_config={"loop_num_passes": 3},
    )
    model.eval()
    print(f"Model loaded in {time.time() - t1:.1f}s: {type(model)}")
    print(f"VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB, reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

    # Locate source file of the text model so we know exact hook points
    src_file = inspect.getsourcefile(type(model))
    print(f"Model source file: {src_file}")

    # Dump top-level architecture & config summary
    info = {
        "model_class": str(type(model)),
        "source_file": str(src_file),
        "config": model.config.to_dict(),
        "top_modules": [name for name, _ in model.named_children()],
        "language_model_children": [
            name for name, _ in model.model.language_model.named_children()
        ] if hasattr(model, "model") and hasattr(model.model, "language_model") else [],
    }
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2, default=str))

    # Dump key class forward signatures from modeling file
    if src_file and Path(src_file).exists():
        text = Path(src_file).read_text()
        (out_dir / "modeling_source.py").write_text(text)
        print(f"Saved modeling source ({len(text.splitlines())} lines) to {out_dir / 'modeling_source.py'}")

    # Run a quick multimodal forward + generate at loop_num_passes=1 vs 3
    img = make_synthetic_counting_image()
    img.save(out_dir / "test_shapes.png")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "How many red circles and how many blue squares are in this image? Answer concisely."},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    print("Input keys & shapes:", {k: tuple(v.shape) if hasattr(v, "shape") else type(v) for k, v in inputs.items()})
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    # Inspect how image tokens are represented in input_ids
    input_ids = inputs["input_ids"][0]
    special_img_id = getattr(model.config, "image_token_id", None)
    if special_img_id is not None:
        n_img = int((input_ids == special_img_id).sum().item())
        print(f"image_token_id={special_img_id}, num_image_tokens={n_img} / total={len(input_ids)}")

    results = {}
    for passes in [1, 3]:
        # Try mutating loop_num_passes in-place if stored on config
        if hasattr(model.config, "text_config"):
            model.config.text_config.loop_num_passes = passes
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            if hasattr(model.model.language_model.config, "loop_num_passes"):
                model.model.language_model.config.loop_num_passes = passes
        t_gen = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        elapsed = time.time() - t_gen
        gen_text = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False)
        print(f"\n--- loop_num_passes={passes} ({elapsed:.1f}s) ---\n{gen_text}\n")
        results[str(passes)] = {"elapsed_s": elapsed, "text": gen_text}

    (out_dir / "smoke_outputs.json").write_text(json.dumps(results, indent=2))
    print("Smoke test complete!")


if __name__ == "__main__":
    main()
