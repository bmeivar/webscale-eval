"""INSTRE: ground truth, feature extraction in the ILIAS feature space, per-query positives.

gnd_instre.mat holds imlist (27,293 gallery images), qimlist (1,250 queries) and, per query,
1-indexed positives into imlist and a query bounding box [x1, y1, x2, y2].
DINOv3 uses the ILIAS preprocessing (longest side 768, pad to a multiple of 16, ImageNet
normalization). The other backbones use the ILIAS feature-extraction repository."""
import sys
import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from .config import INSTRE_ROOT, CACHE

DINOV3_HF = "facebook/dinov3-vitl16-pretrain-lvd1689m"
ILIAS_REPO_CFG = {
    "dinov2_vitl14": ("fb", "dinov2_vitl14", 724),
    "siglip_384": ("timm", "vit_large_patch16_siglip_384.webli", 512),
    "siglip2_512": ("timm", "vit_large_patch16_siglip_512.v2_webli", 724),
    "pe_core_336": ("timm", "vit_pe_core_large_patch14_336.fb", 512),
}


def load_gnd():
    m = scipy.io.loadmat(INSTRE_ROOT / "gnd_instre.mat", squeeze_me=True)
    imlist = [str(x) for x in m["imlist"]]
    qimlist = [str(x) for x in m["qimlist"]]
    pos = [np.atleast_1d(g["ok"]).astype(np.int64) - 1 for g in m["gnd"]]
    bbx = [np.atleast_1d(g["bbx"]).astype(int) for g in m["gnd"]]
    return imlist, qimlist, pos, bbx


def ilias_preprocess(img, largest_side=768, patch=16):
    import torchvision.transforms.functional as TVF
    w, h = img.size
    scale = largest_side / max(w, h)
    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.LANCZOS)
    w, h = img.size
    pw, ph = (patch - w % patch) % patch, (patch - h % patch) % patch
    if pw or ph:
        canvas = Image.new("RGB", (w + pw, h + ph), (0, 0, 0))
        canvas.paste(img, (0, 0))
        img = canvas
    t = TVF.normalize(TVF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return t.unsqueeze(0)


def _dinov3_encoder(device):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(DINOV3_HF, torch_dtype=torch.bfloat16).eval().to(device)

    @torch.no_grad()
    def enc(img):
        x = ilias_preprocess(img).to(device, dtype=torch.bfloat16)
        out = model(pixel_values=x)
        return F.normalize(out.last_hidden_state[:, 0].float(), dim=-1).cpu().squeeze(0)

    return enc


def _ilias_repo_encoder(backbone, ilias_repo, device):
    sys.path.insert(0, str(ilias_repo))
    from src.model.feature_extractor import FeatureExtractor
    from src.datasets.transforms import InferenceTransforms
    fw, name, res = ILIAS_REPO_CFG[backbone]
    ex = FeatureExtractor[fw.upper()].get_model(model=name, pooling="head").to(device).eval()
    tf = InferenceTransforms.RESIZE_LARGE.get_transforms(resolution=res, min_size=0, mean=ex.mean, std=ex.std)

    @torch.no_grad()
    def enc(img):
        x = tf(img).unsqueeze(0).to(device)
        return F.normalize(ex(x, [1], [0]).float(), dim=-1).cpu().squeeze(0)

    return enc


def encode_instre(backbone, device="cuda", ilias_repo=None):
    """Gallery and query-crop features, cached under CACHE/instre_<backbone>_{gallery,query}.pt."""
    CACHE.mkdir(parents=True, exist_ok=True)
    gcache = CACHE / f"instre_{backbone}_gallery.pt"
    qcache = CACHE / f"instre_{backbone}_query.pt"
    imlist, qimlist, pos, bbx = load_gnd()
    if gcache.exists() and qcache.exists():
        return torch.load(gcache), torch.load(qcache), pos
    if backbone == "dinov3_vitl16":
        enc = _dinov3_encoder(device)
    else:
        if ilias_repo is None:
            raise SystemExit("set --ilias-repo to the ILIAS feature_extraction folder for this backbone")
        enc = _ilias_repo_encoder(backbone, ilias_repo, device)
    gf = torch.stack([enc(Image.open(INSTRE_ROOT / r).convert("RGB")) for r in tqdm(imlist, desc=f"{backbone} gallery")])
    torch.save(gf, gcache)
    qf = []
    for r, bb in tqdm(list(zip(qimlist, bbx)), desc=f"{backbone} queries"):
        x1, y1, x2, y2 = [int(v) for v in bb]
        qf.append(enc(Image.open(INSTRE_ROOT / r).convert("RGB").crop((x1, y1, x2, y2))))
    qf = torch.stack(qf)
    torch.save(qf, qcache)
    return gf, qf, pos


def instre_positives(backbone, device="cuda"):
    """Q (nq, d) on device, per-query positive scores sorted descending, and s*."""
    gf, qf, pos = encode_instre(backbone, device)
    G, Q = gf.to(device), qf.to(device)
    pos_sims = [np.sort((Q[i] @ G[torch.from_numpy(p).to(device)].T).cpu().numpy())[::-1] for i, p in enumerate(pos)]
    return Q, pos_sims, np.array([ps[0] for ps in pos_sims])
