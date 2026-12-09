import contextlib, os, sys
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = os.path.join(ROOT, "detectors")
W = os.path.join(DET, "weights")
_CONFLICTS = ("models", "networks", "data", "utils", "dataloader", "custom_transforms", "dataprocessor_hf",
              "custom_sampler")


@contextlib.contextmanager
def repo_path(repo):
    for k in list(sys.modules):
        if k.split(".")[0] in _CONFLICTS:
            del sys.modules[k]
    sys.path.insert(0, repo)
    try:
        yield
    finally:
        sys.path.remove(repo)
        for k in list(sys.modules):
            if k.split(".")[0] in _CONFLICTS:
                del sys.modules[k]


def _norm(x, mean, std):
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x - m) / s


def _to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIPN = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])


def _crop_multiple(img, m):
    w, h = img.size
    return img if (w % m == 0 and h % m == 0) else img.crop((0, 0, w - w % m, h - h % m))


class Detector:
    name = ""
    batch_size = 32

    def __init__(self, device="cuda"):
        self.device = device

    def preprocess(self, img):
        raise NotImplementedError

    @torch.inference_mode()
    def forward(self, x):
        raise NotImplementedError

    def score(self, imgs):
        x = torch.stack([self.preprocess(i) for i in imgs]).to(self.device)
        return self.forward(x).float().cpu().numpy().reshape(-1)


class NPR(Detector):
    name, batch_size = "npr", 32

    def __init__(self, device="cuda"):
        super().__init__(device)
        with repo_path(os.path.join(DET, "NPR-DeepfakeDetection")):
            from networks.resnet import resnet50
            m = resnet50(num_classes=1)


        m.load_state_dict(torch.load(os.path.join(DET, "NPR-DeepfakeDetection", "model_epoch_last_3090.pth"),
                                     map_location="cpu", weights_only=True), strict=True)
        self.m = m.to(device).eval()

    def preprocess(self, img):
        return _norm(_to_tensor(_crop_multiple(img, 2)), *IMNET)

    @torch.inference_mode()
    def forward(self, x):
        return self.m(x)[:, 0]


class UnivFD(Detector):
    name, batch_size = "univfd", 64

    def __init__(self, device="cuda"):
        super().__init__(device)


        import clip
        model, _ = clip.load(os.path.join(W, "clip", "ViT-L-14.pt"), device="cpu")
        self.clip = model.visual.to(device).eval()
        self.fc = torch.nn.Linear(768, 1)
        self.fc.load_state_dict(torch.load(os.path.join(DET, "UniversalFakeDetect", "pretrained_weights",
                                                        "fc_weights.pth"), map_location="cpu", weights_only=True))
        self.fc = self.fc.to(device).eval()

    def preprocess(self, img):
        w, h = img.size
        if min(w, h) < 224:
            f = 224 / min(w, h)
            img = img.resize((max(224, round(w * f)), max(224, round(h * f))), Image.BICUBIC)
        w, h = img.size
        l, t = int(round((w - 224) / 2.0)), int(round((h - 224) / 2.0))
        return _norm(_to_tensor(img.crop((l, t, l + 224, t + 224))), *CLIPN)

    @torch.inference_mode()
    def forward(self, x):
        return self.fc(self.clip(x.type(self.clip.conv1.weight.dtype)).float())[:, 0]


class BFree(Detector):
    name, batch_size = "bfree", 16

    def __init__(self, device="cuda"):
        super().__init__(device)
        code = os.path.join(DET, "B-Free", "code")
        with repo_path(code):
            import yaml
            from networks import get_network, load_weights
            cfg = yaml.safe_load(open(os.path.join(code, "weights", "BFREE_dino2reg4", "config.yaml")))
            m = load_weights(get_network(cfg["arch"]),
                             os.path.join(code, "weights", "BFREE_dino2reg4", cfg["weights_file"]))
        assert cfg["norm_type"] == "resnet"
        self.m = m.to(device).eval()

    def preprocess(self, img):
        return _norm(_to_tensor(img), *IMNET)

    @torch.inference_mode()
    def forward(self, x):
        out = self.m(x)
        return out[:, 0] if out.shape[1] == 1 else out[:, 1] - out[:, 0]


class CommFor(Detector):
    name, batch_size = "commfor", 64

    def __init__(self, device="cuda"):
        super().__init__(device)
        import torchvision.transforms as T
        repo = os.path.join(DET, "Community-Forensics")
        with repo_path(repo):
            import models as cf_models
            m = cf_models.ViTClassifier.from_pretrained("OwensLab/commfor-model-384", device="cpu")
        self.m = m.to(device).eval()


        self.tf = T.Compose([T.Resize(440), T.CenterCrop(384), T.ToTensor(), T.Normalize(*IMNET)])

    def preprocess(self, img):
        return self.tf(img)

    @torch.inference_mode()
    def forward(self, x):
        return self.m(x).reshape(-1)


class AIDE(Detector):
    name, batch_size = "aide", 16
    CKPT = os.path.join(W, "aide", "sd14_train.pth")

    def __init__(self, device="cuda"):
        super().__init__(device)
        from huggingface_hub import hf_hub_download
        convnext = hf_hub_download("laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup",
                                   "open_clip_pytorch_model.bin")
        with repo_path(os.path.join(DET, "AIDE")):
            from models.AIDE import AIDE as build
            from data.dct import DCT_base_Rec_Module
            m = build(resnet_path=None, convnext_path=convnext)
            self.dct = DCT_base_Rec_Module()
        ck = torch.load(self.CKPT, map_location="cpu", weights_only=True)
        sd = ck.get("model", ck)
        missing, unexpected = m.load_state_dict(sd, strict=False)

        bad = [k for k in missing if not k.startswith("openclip_convnext_xxl.")]
        assert not bad and not unexpected, (bad[:5], unexpected[:5])
        self.m = m.to(device).eval()

    def preprocess(self, img):
        import torch.nn.functional as F
        x = _to_tensor(img)
        parts = list(self.dct(x)) + [x]

        def tr(t):

            t = F.interpolate(t.unsqueeze(0), size=(256, 256), mode="bilinear", antialias=False,
                              align_corners=False)[0]
            return _norm(t, *IMNET)
        return torch.stack([tr(p) for p in parts], 0)

    @torch.inference_mode()
    def forward(self, x):
        out = self.m(x)
        return out[:, 1] - out[:, 0]


class Aeroblade(Detector):
    name, batch_size = "aeroblade", 8
    AES = [("CompVis/stable-diffusion-v1-1", "vae"), ("sd2-community/stable-diffusion-2-base", "vae"),
           ("kandinsky-community/kandinsky-2-1", "movq")]

    def __init__(self, device="cuda"):
        super().__init__(device)
        import lpips
        from diffusers import AutoencoderKL, VQModel
        self.aes = []
        for repo, sub in self.AES:
            cls = VQModel if sub == "movq" else AutoencoderKL
            self.aes.append(cls.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float32).to(device).eval())
        self.lp = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()

    def preprocess(self, img):
        return _to_tensor(_crop_multiple(img, 8))

    def _lpips_layer2(self, a, b):
        _, per_layer = self._patched(a, b)
        return per_layer[1].mean((1, 2, 3))

    def _patched(self, in0, in1):
        import lpips as L
        m = self.lp
        in0, in1 = m.scaling_layer(2 * in0 - 1), m.scaling_layer(2 * in1 - 1)
        o0, o1 = m.net.forward(in0), m.net.forward(in1)
        res = []
        for k in range(m.L):
            d = (L.normalize_tensor(o0[k]) - L.normalize_tensor(o1[k])) ** 2
            res.append(L.spatial_average(m.lins[k](d), keepdim=True))
        return sum(res), res

    MAX_PIXELS = 8 * 384 * 384

    @torch.inference_mode()
    def forward(self, x):
        n = max(1, self.MAX_PIXELS // (x.shape[-1] * x.shape[-2]))
        return torch.cat([self._forward(c) for c in x.split(n)])

    def _forward(self, x):
        g = torch.Generator(self.device).manual_seed(1)
        dists = []
        for ae in self.aes:
            enc = ae.encode(x * 2 - 1)
            if hasattr(enc, "latent_dist"):
                z = enc.latent_dist.sample(generator=g)
                y = ae.decode(z).sample
            else:
                y = ae.decode(enc.latents, force_not_quantize=True).sample
            y = ((y / 2 + 0.5).clamp(0, 1) * 255).round() / 255
            dists.append(self._lpips_layer2(x, y))
        return -torch.stack(dists, 0).min(0).values


REGISTRY = {c.name: c for c in [NPR, UnivFD, AIDE, Aeroblade, BFree, CommFor]}
ALL = ["npr", "univfd", "aide", "aeroblade", "bfree", "commfor"]
