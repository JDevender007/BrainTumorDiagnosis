"""Perceptual hash (pHash) utilities for near-duplicate cluster splitting.

BRISC (and the other 2D pools on disk) contain the same scan under different
encodings / augmentations. An image-level random split therefore leaks.
We cluster near-duplicates (pHash Hamming distance <= 6) with union-find and
assign whole clusters to one split (cluster-grouped split). This does NOT
create patient-level independence (no patient IDs exist in BRISC filenames);
it only prevents near-duplicate images from spanning train/val.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn


def phash64(path: str | Path, hash_size: int = 8) -> int:
    """64-bit DCT perceptual hash of an image file."""
    img = Image.open(path).convert("L").resize((32, 32), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float64)
    dct = dctn(arr, norm="ortho")[:hash_size, :hash_size]
    med = np.median(dct)
    bits = (dct > med).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_near_duplicates(hashes: list[int], max_distance: int = 6) -> list[int]:
    """Union-find clustering over pairwise Hamming distances (O(n^2), n ~ 5k is fine)."""
    n = len(hashes)
    uf = UnionFind(n)
    arr = np.array(hashes, dtype=np.uint64)
    for i in range(n):
        xor = arr[i] ^ arr[i + 1:]
        dist = np.array([bin(int(v)).count("1") for v in xor])
        for j in np.nonzero(dist <= max_distance)[0]:
            uf.union(i, i + 1 + int(j))
    roots: dict[int, int] = {}
    out: list[int] = []
    for i in range(n):
        r = uf.find(i)
        if r not in roots:
            roots[r] = len(roots)
        out.append(roots[r])
    return out
