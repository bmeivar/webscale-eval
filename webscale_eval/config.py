"""Paths and constants. Every data path is taken from an environment variable."""
import os
from pathlib import Path

ILIAS_FEATURES = Path(os.environ.get("ILIAS_FEATURES", "data/ilias_features"))
INSTRE_ROOT = Path(os.environ.get("INSTRE_ROOT", "data/instre"))
GLDV2_ROOT = Path(os.environ.get("GLDV2_ROOT", "data/gldv2"))
RESULTS = Path(os.environ.get("RESULTS", "results"))
CACHE = Path(os.environ.get("CACHE", "cache"))
FIGS = Path(os.environ.get("FIGS", "figures/out"))

SERVER_BASE = "https://vrg.fel.cvut.cz/ilias_data/features"
BACKBONES = {
    "dinov3_vitl16": "dinov3_vitl16",
    "dinov2_vitl14": "dinov2_vitl14",
    "siglip_384": "vit_large_patch16_siglip_384.webli",
    "siglip2_512": "vit_large_patch16_siglip_512.v2_webli",
    "pe_core_336": "vit_pe_core_large_patch14_336.fb",
}
NAMES = {"dinov3_vitl16": "DINOv3", "dinov2_vitl14": "DINOv2", "siglip_384": "SigLIP",
         "siglip2_512": "SigLIP2", "pe_core_336": "PE-core"}
ORDER = ["dinov2_vitl14", "siglip_384", "siglip2_512", "pe_core_336", "dinov3_vitl16"]

N_SHARDS = 100
SHARD_FILES = [f"features_distractors_{i:05d}.hdf5" for i in range(N_SHARDS)]
AUX_FILES = ["features_positives.hdf5", "features_image_queries.hdf5"]

K_ILIAS = 1000
K_GLDV2 = 100
TOP_T = 4000
SAMPLE_FRAC = 0.05            # Table 2 and the threshold sweep: the first int(SAMPLE_FRAC * M) rows
SAMPLE_ROWS = 5_000_000       # Tables 7, 8, 12 and App. B statistics: the first 5,000,000 rows
EMPTY_SCORE = -1e9


def feat_dir(backbone):
    return ILIAS_FEATURES / BACKBONES[backbone]


def shard_paths(backbone):
    return [feat_dir(backbone) / f for f in SHARD_FILES]


def feature_url(backbone, filename):
    return f"{SERVER_BASE}/{BACKBONES[backbone]}/{filename}"
