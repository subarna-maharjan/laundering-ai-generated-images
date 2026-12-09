import argparse, csv, json, os, time
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


CFG = {
    "sdxl":           dict(path="sdxl_base_1.0",  size=1024, steps=30, guidance=5.0, offload=False),
    "flux1_schnell":  dict(path="flux1_schnell",  size=1024, steps=4,  guidance=0.0, offload=True),
    "flux2_klein_9b": dict(path="flux2_klein_9b", size=1024, steps=4,  guidance=1.0, offload=True),
    "qwen_image_2.1": dict(path="qwen_image_2.1", size=1024, steps=40, guidance=None, offload=True),
    "glm_image":      dict(path="glm_image",      size=1024, steps=50, guidance=1.5, offload=True),
    "janus_pro_7b":   dict(path="janus_pro_7b",   size=384,  steps=None, guidance=5.0, offload=False),
}


def load(gen, cfg):
    path = os.path.join(MODELS, cfg["path"])
    if gen == "janus_pro_7b":
        from transformers import JanusForConditionalGeneration, JanusProcessor
        proc = JanusProcessor.from_pretrained(path)
        model = JanusForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda").eval()
        return (proc, model)
    import diffusers
    cls, dtype, kw = {
        "sdxl":           ("StableDiffusionXLPipeline", torch.float16, dict(variant="fp16")),
        "flux1_schnell":  ("FluxPipeline", torch.bfloat16, {}),
        "flux2_klein_9b": ("Flux2KleinPipeline", torch.bfloat16, {}),
        "qwen_image_2.1": ("QwenImage21Pipeline", torch.bfloat16, {}),
        "glm_image":      ("GlmImagePipeline", torch.bfloat16, {}),
    }[gen]
    pipe = getattr(diffusers, cls).from_pretrained(path, torch_dtype=dtype, **kw)
    if cfg["offload"]:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.inference_mode()
def generate(gen, cfg, obj, prompt, seed):
    g = torch.Generator("cpu").manual_seed(seed)
    if gen == "janus_pro_7b":
        proc, model = obj
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)

        inputs = proc(text=[text], generation_mode="image", return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        model.generation_config.num_return_sequences = 1
        model.generation_config.guidance_scale = cfg["guidance"]


        model.generation_config.max_length = 1024
        out = model.generate(**inputs, generation_mode="image", do_sample=True, use_cache=True)
        dec = model.decode_image_tokens(out)


        ip = proc.image_processor
        x = dec.float()[0]
        if x.shape[0] == 3:
            x = x.permute(1, 2, 0)
        assert x.shape[-1] == 3, x.shape
        mean = torch.tensor(ip.image_mean, device=x.device)
        std = torch.tensor(ip.image_std, device=x.device)
        x = ((x * std + mean) * 255).round().clamp(0, 255).to(torch.uint8)
        return Image.fromarray(x.cpu().numpy())
    kw = dict(prompt=prompt, height=cfg["size"], width=cfg["size"],
              num_inference_steps=cfg["steps"], generator=g)
    if cfg["guidance"] is not None:
        kw["guidance_scale"] = cfg["guidance"]
    if gen == "flux1_schnell":
        kw["max_sequence_length"] = 256
    return obj(**kw).images[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=list(CFG))
    ap.add_argument("--captions", default=os.path.join(ROOT, "data", "coco", "captions_1000.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "generated"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N captions (smoke test)")
    ap.add_argument("--shard", default="0/1", help="k/n: this job does every n-th caption starting at k "
                    "(run n jobs in parallel for slow generators; outputs and resume are shared)")
    a = ap.parse_args()

    cfg = CFG[a.gen]
    rows = list(csv.DictReader(open(a.captions)))
    rows = [r for r in rows if r.get("role", "prompt") == "prompt"][: a.limit]
    k, n = map(int, a.shard.split("/"))
    rows = rows[k::n]
    out_dir = os.path.join(a.out, a.gen)
    os.makedirs(out_dir, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(os.path.join(out_dir, f"{int(r['image_id']):012d}.png"))]
    print(f"[{a.gen}] {len(rows) - len(todo)} done, {len(todo)} to generate -> {out_dir}", flush=True)
    if not todo:
        return

    t0 = time.time()
    obj = load(a.gen, cfg)
    print(f"[{a.gen}] loaded in {time.time() - t0:.0f}s; torch {torch.__version__}, "
          f"{torch.cuda.get_device_name(0)}", flush=True)

    meta = open(os.path.join(out_dir, "metadata.jsonl"), "a")
    for k, r in enumerate(todo):
        seed, t = int(r["seed"]), time.time()
        img = generate(a.gen, cfg, obj, r["caption"], seed)
        name = f"{int(r['image_id']):012d}.png"
        img.convert("RGB").save(os.path.join(out_dir, name + ".tmp"), format="PNG")
        os.replace(os.path.join(out_dir, name + ".tmp"), os.path.join(out_dir, name))
        dt = time.time() - t
        meta.write(json.dumps(dict(file=name, image_id=int(r["image_id"]), caption_id=int(r["caption_id"]),
                                   prompt=r["caption"], seed=seed, generator=a.gen,
                                   size=list(img.size), steps=cfg["steps"], guidance=cfg["guidance"],
                                   seconds=round(dt, 2))) + "\n")
        meta.flush()
        print(f"[{a.gen}] {k + 1}/{len(todo)} {name} {img.size} {dt:.1f}s", flush=True)
    print(f"[{a.gen}] finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
