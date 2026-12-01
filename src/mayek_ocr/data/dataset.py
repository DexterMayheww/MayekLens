"""Multi-Size Aspect-Preserving (MSR) Bucketed Dataset & DataLoader for MayekFormer-2D v2.

Preserves natural glyph proportions at H=64 by padding each image horizontally to the
smallest width bucket in `[128, 256, 384, 512, 768]` and grouping same-bucket samples
into homogeneous batches for maximum L4/T4 GPU utilization.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

from mayek_ocr.unicode_grammar import BOS_ID, EOS_ID, PAD_ID, MeeteiMayekVocab


def pick_width_bucket(width: int, buckets: Sequence[int] = (128, 256, 384, 512, 768)) -> int:
    for b in buckets:
        if width <= b:
            return b
    return buckets[-1]


def preprocess_line_image(
    img: Image.Image,
    target_height: int = 64,
    bucket_width: int = 256,
) -> torch.Tensor:
    """Aspect-preserving resize to H=target_height + edge-padded to bucket_width, normalized to [-1, 1]."""
    rgb = img.convert("RGB")
    scale = target_height / max(rgb.height, 1)
    new_w = max(8, min(bucket_width, int(round(rgb.width * scale))))
    resized = rgb.resize((new_w, target_height), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32)  # [H, new_w, 3]

    if new_w < bucket_width:
        # Pad right edge with median border color instead of harsh black zero-padding
        edge_col = np.median(arr[:, -min(4, new_w) :, :], axis=(0, 1))
        pad = np.broadcast_to(edge_col[None, None, :], (target_height, bucket_width - new_w, 3)).copy()
        arr = np.concatenate([arr, pad], axis=1)

    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous() / 127.5 - 1.0  # [-1, 1]
    return tensor


class MeeteiLineDataset(Dataset):
    """Manifest-backed dataset producing image tensors, CTC targets, 3-slot aux targets, and OrthoRefine sequences."""

    def __init__(
        self,
        manifest_path: Path,
        vocab: MeeteiMayekVocab,
        target_height: int = 64,
        width_buckets: Sequence[int] = (128, 256, 384, 512, 768),
        max_text_len: int = 150,
    ) -> None:
        self.root = manifest_path.parent
        self.vocab = vocab
        self.target_height = target_height
        self.width_buckets = tuple(width_buckets)
        self.max_text_len = max_text_len

        self.records: List[Dict[str, Any]] = []
        self.bucket_ids: List[int] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = vocab.normalize(rec["text"])
                if not text or len(text) > max_text_len:
                    continue
                # Compute scaled width at target_height to assign bucket
                h = max(1, int(rec.get("height", target_height)))
                w = max(8, int(rec.get("width", 256)))
                scaled_w = int(round(w * (target_height / h)))
                bucket = pick_width_bucket(scaled_w, self.width_buckets)
                rec["text"] = text
                rec["bucket"] = bucket
                self.records.append(rec)
                self.bucket_ids.append(bucket)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img = Image.open(self.root / rec["image"]).convert("RGB")
        bucket = rec["bucket"]
        tensor = preprocess_line_image(img, target_height=self.target_height, bucket_width=bucket)

        text = rec["text"]
        ctc_ids = self.vocab.encode(text, add_bos_eos=False)
        seq_ids = [BOS_ID] + ctc_ids + [EOS_ID]

        base_ids, cheitap_ids, mod_ids = self.vocab.encode_slots(text)
        # Keep non-zero tokens for sparse aux CTC heads
        base_nz = [x for x in base_ids if x > 0]
        cheitap_nz = [x for x in cheitap_ids if x > 0]
        mod_nz = [x for x in mod_ids if x > 0]

        return {
            "image": tensor,
            "bucket": bucket,
            "text": text,
            "ctc_ids": ctc_ids,
            "seq_ids": seq_ids,
            "base_ids": base_nz,
            "cheitap_ids": cheitap_nz,
            "mod_ids": mod_nz,
            "domain_id": int(rec.get("domain_id", 0)),
        }


class BucketBatchSampler(Sampler[List[int]]):
    """Groups indices by MSR width bucket so every batch shares an identical width tensor."""

    def __init__(
        self,
        bucket_ids: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.bucket_ids = list(bucket_ids)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups: Dict[int, List[int]] = {}
        for idx, b in enumerate(self.bucket_ids):
            groups.setdefault(b, []).append(idx)

        batches: List[List[int]] = []
        for idxs in groups.values():
            if self.shuffle:
                rng.shuffle(idxs)
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i : i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        groups: Dict[int, int] = {}
        for b in self.bucket_ids:
            groups[b] = groups.get(b, 0) + 1
        total = 0
        for cnt in groups.values():
            total += cnt // self.batch_size if self.drop_last else (cnt + self.batch_size - 1) // self.batch_size
        return total


def collate_mayek_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-width items (padding to max width inside batch if mixed)."""
    max_w = max(item["image"].shape[-1] for item in batch)
    imgs = []
    for item in batch:
        im = item["image"]
        if im.shape[-1] < max_w:
            pad_w = max_w - im.shape[-1]
            edge = im[:, :, -1:].expand(-1, -1, pad_w)
            im = torch.cat([im, edge], dim=-1)
        imgs.append(im)
    images = torch.stack(imgs, dim=0)

    def _pack_ctc(key: str) -> Tuple[torch.Tensor, torch.Tensor]:
        flat: List[int] = []
        lens: List[int] = []
        for item in batch:
            ids = item[key]
            flat.extend(ids)
            lens.append(len(ids))
        return torch.tensor(flat, dtype=torch.long), torch.tensor(lens, dtype=torch.long)

    ctc_targets, ctc_lengths = _pack_ctc("ctc_ids")
    base_targets, base_lengths = _pack_ctc("base_ids")
    cheitap_targets, cheitap_lengths = _pack_ctc("cheitap_ids")
    mod_targets, mod_lengths = _pack_ctc("mod_ids")

    max_seq = max(len(item["seq_ids"]) for item in batch)
    seq_ids = torch.full((len(batch), max_seq), PAD_ID, dtype=torch.long)
    for i, item in enumerate(batch):
        s = item["seq_ids"]
        seq_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    return {
        "images": images,
        "texts": [item["text"] for item in batch],
        "ctc_targets": ctc_targets,
        "ctc_lengths": ctc_lengths,
        "base_targets": base_targets,
        "base_lengths": base_lengths,
        "cheitap_targets": cheitap_targets,
        "cheitap_lengths": cheitap_lengths,
        "mod_targets": mod_targets,
        "mod_lengths": mod_lengths,
        "seq_ids": seq_ids,
        "domain_ids": torch.tensor([item["domain_id"] for item in batch], dtype=torch.long),
    }
