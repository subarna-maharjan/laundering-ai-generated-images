import csv, glob, io, os, zipfile, zlib
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
COCO = os.path.join(ROOT, "data", "coco")
CAPTIONS = os.path.join(COCO, "captions_1000.csv")
REAL_RAW = os.path.join(COCO, "real_1000")
GEN_RAW = os.path.join(ROOT, "outputs", "generated")
IMAGES = os.path.join(ROOT, "data", "images")
RESULTS = os.path.join(ROOT, "results")

GENS = ["sdxl", "flux1_schnell", "flux2_klein_9b", "qwen_image_2.1", "glm_image", "janus_pro_7b"]
CROP = 384
JPEG_Q = 95


def read_captions():
    return list(csv.DictReader(open(CAPTIONS)))


def stem(image_id):
    return f"{int(image_id):012d}"


def center_crop(img: Image.Image, size=CROP) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        return img
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def encode(img: Image.Image, fmt="jpg", quality=JPEG_Q) -> bytes:
    buf = io.BytesIO()
    x = Image.fromarray(np.asarray(img.convert("RGB")))
    if fmt == "jpg":
        x.save(buf, format="JPEG", quality=quality, subsampling=2)
    else:
        x.save(buf, format="PNG")
    return buf.getvalue()


class Group:

    def __init__(self, level, op, group, flush_every=50):
        self.path = os.path.join(IMAGES, level, op, group + ".zip")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.names = set()
        if os.path.exists(self.path):
            with zipfile.ZipFile(self.path) as z:
                self.names = set(z.namelist())
        self.stems = {os.path.splitext(n)[0] for n in self.names}
        self.buf, self.flush_every = [], flush_every

    def __contains__(self, s):
        return s in self.stems

    def add(self, s, img, fmt="jpg", quality=JPEG_Q):
        self.buf.append((f"{s}.{fmt}", encode(img, fmt, quality)))
        self.stems.add(s)
        if len(self.buf) >= self.flush_every:
            self.flush()

    def add_bytes(self, name, data):
        self.buf.append((name, data))
        self.stems.add(os.path.splitext(name)[0])
        if len(self.buf) >= self.flush_every:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        with zipfile.ZipFile(self.path, "a", compression=zipfile.ZIP_STORED) as z:
            for name, data in self.buf:
                z.writestr(name, data)
                self.names.add(name)
        self.buf = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush()

    def __len__(self):
        return len(self.stems)


_ZIPS = {}


def _zip(path):
    key = (os.getpid(), path)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(path)
    return _ZIPS[key]


def read_bytes(rel_or_abs):
    p = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(ROOT, rel_or_abs)
    if ".zip/" in p:
        zp, member = p.split(".zip/", 1)
        return _zip(zp + ".zip").read(member)
    with open(p, "rb") as f:
        return f.read()


def open_image(path) -> Image.Image:
    with Image.open(io.BytesIO(read_bytes(path))) as im:
        return im.convert("RGB")


def image_size(path):
    with Image.open(io.BytesIO(read_bytes(path))) as im:
        return im.size


def load_rgb(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


AE_NAMES = GENS


class Reencoder:

    def __init__(self, name, device="cuda"):
        import torch
        self.name, self.device, self.torch = name, device, torch
        p = os.path.join(MODELS, {"sdxl": "sdxl_base_1.0", "flux1_schnell": "flux1_schnell",
                                  "flux2_klein_9b": "flux2_klein_9b", "qwen_image_2.1": "qwen_image_2.1",
                                  "glm_image": "glm_image", "janus_pro_7b": "janus_pro_7b"}[name])
        if name == "janus_pro_7b":
            from transformers import JanusForConditionalGeneration
            full = JanusForConditionalGeneration.from_pretrained(p, dtype=torch.float32)
            self.ae = full.model.vqmodel.to(device).eval()
            del full
        else:
            import diffusers
            cls = {"sdxl": "AutoencoderKL", "flux1_schnell": "AutoencoderKL", "glm_image": "AutoencoderKL",
                   "flux2_klein_9b": "AutoencoderKLFlux2", "qwen_image_2.1": "AutoencoderKLQwenImage21"}[name]
            self.ae = getattr(diffusers, cls).from_pretrained(p, subfolder="vae", torch_dtype=torch.float32)
            self.ae = self.ae.to(device).eval()

    def __call__(self, img: Image.Image) -> Image.Image:
        torch = self.torch
        x = torch.from_numpy(np.asarray(img.convert("RGB"))).permute(2, 0, 1).float().div(255)
        x = (x * 2 - 1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            if self.name == "janus_pro_7b":
                assert x.shape[-2:] == (384, 384), "Janus VQ tokenizer is fixed at 384x384"
                tok = self.ae.encode(x).image_tokens.view(1, -1)
                y = self.ae.decode(tok)
            elif self.name == "qwen_image_2.1":

                xa = torch.cat([x, torch.ones_like(x[:, :1])], 1).unsqueeze(2)
                z = self.ae.encode(xa).latent_dist.mode()
                y = self.ae.decode(z).sample[:, :3, 0]
            else:
                z = self.ae.encode(x).latent_dist.mode()
                y = self.ae.decode(z).sample
        y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(y)


def group_info(group):
    if group == "real":
        return "real", "coco", 0
    if group.startswith("fake_"):
        return "fake", group[5:], 1
    if group.startswith("probe_"):
        return "probe", group[6:], 1
    if group.startswith("anchor_real_"):
        return "anchor_real", group[12:], 0
    if group.startswith("anchor_fake_"):
        return "anchor_fake", group[12:], 1
    raise ValueError(group)


def _row(path, level, op, group, s, caps):
    kind, source, label = group_info(group)
    c = caps.get(s)
    if c is not None:
        role, split = c["role"], c["split"]
    else:
        role = "anchor"
        split = "calib" if zlib.crc32(s.encode()) % 5 == 0 else "test"
    return dict(path=path, level=level, op=op, group=group, kind=kind, source=source, label=label,
                stem=s, role=role, split=split)


def build_manifest(levels=None):
    rows_c = read_captions()
    caps = {stem(r["image_id"]): r for r in rows_c}
    rows = []
    for zp in sorted(glob.glob(os.path.join(IMAGES, "L*", "*", "*.zip"))):
        level = zp.split(os.sep)[-3]
        if levels and level not in levels:
            continue
        op, group = zp.split(os.sep)[-2], os.path.basename(zp)[:-4]
        rel = os.path.relpath(zp, ROOT)
        with zipfile.ZipFile(zp) as z:
            for n in sorted(z.namelist()):
                rows.append(_row(f"{rel}/{n}", level, op, group, os.path.splitext(n)[0], caps))
    if not levels or "L0" in levels:
        for r in rows_c:
            s = stem(r["image_id"])
            rows.append(_row(os.path.relpath(os.path.join(REAL_RAW, r["file_name"]), ROOT), "L0", "raw",
                             "real", s, caps))
            if r["role"] != "prompt":
                continue
            for g in GENS:
                f = os.path.join(GEN_RAW, g, s + ".png")
                if os.path.exists(f):
                    rows.append(_row(os.path.relpath(f, ROOT), "L0", "raw", f"fake_{g}", s, caps))
    return rows
