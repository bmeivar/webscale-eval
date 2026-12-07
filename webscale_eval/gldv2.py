"""Google Landmarks v2 retrieval: metadata, feature extraction, and the index pool.

Images live at GLDV2_ROOT/<split>/<id[0]>/<id[1]>/<id[2]>/<id>.jpg; metadata (index.csv,
retrieval_solution_v2.1.csv) under GLDV2_ROOT/meta. Features are float32 memmaps under
GLDV2_ROOT/feats, written in resumable chunks."""
import csv
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from .config import GLDV2_ROOT

META = GLDV2_ROOT / "meta"
FEATS = GLDV2_ROOT / "feats"
DIM = 1024
DINOV3_HF = "facebook/dinov3-vitl16-pretrain-lvd1689m"
TIMM = {
    "dinov2_vitl14": "vit_large_patch14_dinov2",
    "siglip_384": "vit_large_patch16_siglip_384.webli",
    "siglip2_512": "vit_large_patch16_siglip_512.v2_webli",
    "pe_core_336": "vit_pe_core_large_patch14_336.fb",
}


def id2path(split, iid):
    return GLDV2_ROOT / split / iid[0] / iid[1] / iid[2] / f"{iid}.jpg"


def index_ids():
    with open(META / "index.csv") as f:
        return [r[0] for r in csv.reader(f)][1:]


def queries_and_positives():
    qids, pos = [], []
    with open(META / "retrieval_solution_v2.1.csv") as f:
        for r in csv.DictReader(f):
            if r["images"] in ("None", ""):
                continue
            qids.append(r["id"])
            pos.append(r["images"].split(" "))
    return qids, pos


def mmap_path(split, backbone):
    return FEATS / f"{split}_{backbone}.mmap"


class ImgDS(Dataset):
    def __init__(self, paths, tf, fallback):
        self.paths, self.tf, self.fallback = paths, tf, fallback

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", self.fallback)
        return i, self.tf(img)


def _model_and_transform(backbone, device):
    if backbone == "dinov3_vitl16":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(DINOV3_HF, torch_dtype=torch.bfloat16).eval().to(device)
        tf = T.Compose([T.Resize((768, 768)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        return (lambda x: m(pixel_values=x).last_hidden_state[:, 0]), tf, (768, 768)
    import timm
    from timm.data import resolve_model_data_config, create_transform
    m = timm.create_model(TIMM[backbone], pretrained=True, num_classes=0).eval().to(device)
    tf = create_transform(**resolve_model_data_config(m), is_training=False)
    return m, tf, (224, 224)


@torch.no_grad()
def encode(paths, mmap, backbone, device="cuda", batch=32, workers=4, chunk=50_000):
    mmap = Path(mmap)
    done_f = Path(str(mmap) + ".done")
    n = len(paths)
    arr = np.memmap(mmap, dtype="float32", mode=("r+" if mmap.exists() else "w+"), shape=(n, DIM))
    start = int(done_f.read_text()) if done_f.exists() else 0
    if start >= n:
        print(f"{mmap.name} already complete ({n})", flush=True)
        return
    fwd, tf, fallback = _model_and_transform(backbone, device)
    t0, seen = time.time(), start
    for c in range(start, n, chunk):
        e = min(c + chunk, n)
        dl = DataLoader(ImgDS(paths[c:e], tf, fallback), batch_size=batch, num_workers=workers,
                        pin_memory=True, shuffle=False)
        for idx, x in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = fwd(x.to(device, non_blocking=True))
            arr[c + idx.numpy()] = F.normalize(f.float(), dim=-1).cpu().numpy()
            seen += len(idx)
        arr.flush()
        done_f.write_text(str(e))
        rate = (seen - start) / (time.time() - t0 + 1e-9)
        print(f"{mmap.name} {e}/{n}  {rate:.0f} img/s", flush=True)


def _mm(path, n, device):
    return torch.from_numpy(np.ascontiguousarray(np.memmap(path, "float32", "r", shape=(n, DIM)))).to(device)


def load_pool(backbone, device="cuda"):
    """Index features, query features, positive index rows per query, the queries with at least
    one positive, and the non-positive index rows that form the distractor pool."""
    ids = index_ids()
    id2row = {d: i for i, d in enumerate(ids)}
    qids, pos_lists = queries_and_positives()
    I = _mm(mmap_path("index", backbone), len(ids), device)
    Q = _mm(mmap_path("query", backbone), len(qids), device)
    pos_rows = [np.array([id2row[p] for p in pl if p in id2row], int) for pl in pos_lists]
    valid = np.where([len(p) > 0 for p in pos_rows])[0]
    is_pos = np.zeros(len(ids), bool)
    for pr in pos_rows:
        is_pos[pr] = True
    nonpos = np.where(~is_pos)[0]
    return I, Q, pos_rows, valid, nonpos
