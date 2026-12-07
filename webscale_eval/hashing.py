"""Deterministic per-row hashes of the distractor ids, for reproducible partitions of the pool."""
import zlib
import numpy as np


def crc32_hash(ids):
    return np.fromiter((zlib.crc32(x) for x in ids), np.uint64, len(ids))


def basename_bins(ids, nbin):
    """Bin index in [0, nbin) from the CRC-32 of each id's file name."""
    return np.fromiter((zlib.crc32(x.rsplit(b"/", 1)[-1]) % nbin for x in ids), np.int16, len(ids))
