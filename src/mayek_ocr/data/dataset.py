"""Multi-Size Aspect-Preserving (MSR) Bucketed Dataset & DataLoader for MayekFormer-2D v2/v2.1.

Supports:
- JSONL synthetic manifests (`manifest.jsonl`) + extra manifests (e.g., glyph-bank datasets)
- Real-crop TSV label files (`rel_path\\tunicode_text[\\tdomain_id]`)
- Optional 30/70 real-vs-synthetic balanced mixing inside `BucketBatchSampler`
- Lightweight on-the-fly augmentation for oversampled real newspaper/MV crops
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset, Sampler

from mayek_ocr.unicode_grammar import BOS_ID, EOS_ID, PAD_ID, MeeteiMayekVocab

DOMAIN_REAL_NEWSPAPER_MV = 6


def pick_width_bucket(width: int, buckets: Sequence[int] = (128, 256, 384, 512, 768)) -> int:
    for b in buckets:
        if width <= b:
            return b
    return buckets[-1]


def _augment_real_crop(img: Image.Image, rng: random.Random) -> Image.Image:
    """Gentle train-time augmentation for oversampled real crops (prevents memorization without breaking glyphs)."""
    out = img.convert("RGB")
    w, h = out.size

    # Slight photometric jitter (exposure/contrast/color)
    if rng.random() < 0.70:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.84, 1.16))
    if rng.random() < 0.70:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.82, 1.22))
    if rng.random() < 0.40:
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.65, 1.25))

    # Tiny border crop/pad jitter (keeps top Nung headroom safe)
    if w >= 24 and h >= 20 and rng.random() < 0.55:
        dx0 = rng.randint(0, max(1, int(w * 0.02)))
        dx1 = rng.randint(0, max(1, int(w * 0.02)))
        dy0 = rng.randint(0, max(1, int(h * 0.02)))
        dy1 = rng.randint(0, max(1, int(h * 0.03)))
        if w - dx0 - dx1 >= 16 and h - dy0 - dy1 >= 16:
            out = out.crop((dx0, dy0, w - dx1, h - dy1))

    # Mild rotation (±2.2 deg) with median border fill
    if rng.random() < 0.45:
        angle = rng.uniform(-2.2, 2.2)
        arr = np.asarray(out)
        fill = tuple(int(c) for c in np.median(arr[:2, :, :].reshape(-1, 3), axis=0))
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)

    # Mild blur or JPEG re-compression
    if rng.random() < 0.25:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.65)))
    if rng.random() < 0.40:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(52, 88))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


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


def _load_records_from_file(
    source_path: Path,
    vocab: MeeteiMayekVocab,
    target_height: int,
    width_buckets: Sequence[int],
    max_text_len: int,
    default_domain_id: int = 0,
    is_real: bool = False,
) -> List[Dict[str, Any]]:
    """Load OCR line records from a `.jsonl` manifest or `.tsv` (`rel_path\\tunicode_text[\\tdomain_id]`)."""
    root = source_path.parent
    records: List[Dict[str, Any]] = []
    is_tsv = source_path.suffix.lower() in (".tsv", ".txt")

    with open(source_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line or (is_tsv and line.startswith("#")):
                continue

            if is_tsv:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                rel_img = parts[0].strip()
                raw_text = parts[1].strip()
                # Skip optional header row (e.g., `image\ttext` or `rel_path\tunicode_text`)
                if line_no == 0 and rel_img.lower() in ("image", "path", "rel_path", "rel_img_path", "filename"):
                    continue
                img_path = Path(rel_img) if Path(rel_img).is_absolute() else (root / rel_img)
                if not img_path.exists():
                    continue
                domain_id = int(parts[2].strip()) if len(parts) >= 3 and parts[2].strip().isdigit() else default_domain_id
                with Image.open(img_path) as im:
                    w, h = im.size
            else:
                rec = json.loads(line)
                rel_img = rec["image"]
                raw_text = rec["text"]
                img_path = Path(rel_img) if Path(rel_img).is_absolute() else (root / rel_img)
                h = max(1, int(rec.get("height", target_height)))
                w = max(8, int(rec.get("width", 256)))
                domain_id = int(rec.get("domain_id", default_domain_id))

            text = vocab.normalize(raw_text)
            if not text or len(text) > max_text_len:
                continue
            scaled_w = int(round(max(8, w) * (target_height / max(1, h))))
            bucket = pick_width_bucket(scaled_w, width_buckets)
            records.append(
                {
                    "img_path": img_path,
                    "image": rel_img,
                    "text": text,
                    "width": w,
                    "height": h,
                    "bucket": bucket,
                    "domain_id": domain_id,
                    "is_real": is_real,
                }
            )
    return records


class MeeteiLineDataset(Dataset):
    """Manifest/TSV-backed dataset producing image tensors, CTC targets, 3-slot aux targets, and OrthoRefine sequences."""

    def __init__(
        self,
        manifest_path: Path,
        vocab: MeeteiMayekVocab,
        target_height: int = 64,
        width_buckets: Sequence[int] = (128, 256, 384, 512, 768),
        max_text_len: int = 150,
        extra_manifests: Sequence[Path] = (),
        real_tsv_path: Optional[Path] = None,
        augment_real: bool = False,
        default_domain_id: int = 0,
    ) -> None:
        self.root = manifest_path.parent
        self.vocab = vocab
        self.target_height = target_height
        self.width_buckets = tuple(width_buckets)
        self.max_text_len = max_text_len
        self.augment_real = augment_real

        self.records: List[Dict[str, Any]] = []
        primary_is_tsv = manifest_path.suffix.lower() in (".tsv", ".txt")
        self.records.extend(
            _load_records_from_file(
                manifest_path,
                vocab=vocab,
                target_height=target_height,
                width_buckets=self.width_buckets,
                max_text_len=max_text_len,
                default_domain_id=DOMAIN_REAL_NEWSPAPER_MV if primary_is_tsv else default_domain_id,
                is_real=primary_is_tsv,
            )
        )
        for extra in extra_manifests:
            if extra is not None and extra.exists():
                extra_is_tsv = extra.suffix.lower() in (".tsv", ".txt")
                self.records.extend(
                    _load_records_from_file(
                        extra,
                        vocab=vocab,
                        target_height=target_height,
                        width_buckets=self.width_buckets,
                        max_text_len=max_text_len,
                        default_domain_id=DOMAIN_REAL_NEWSPAPER_MV if extra_is_tsv else default_domain_id,
                        is_real=extra_is_tsv,
                    )
                )
        if real_tsv_path is not None and real_tsv_path.exists():
            self.records.extend(
                _load_records_from_file(
                    real_tsv_path,
                    vocab=vocab,
                    target_height=target_height,
                    width_buckets=self.width_buckets,
                    max_text_len=max_text_len,
                    default_domain_id=DOMAIN_REAL_NEWSPAPER_MV,
                    is_real=True,
                )
            )

        self.bucket_ids: List[int] = [r["bucket"] for r in self.records]
        self.real_flags: List[bool] = [bool(r["is_real"]) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img = Image.open(rec["img_path"]).convert("RGB")
        if rec["is_real"] and self.augment_real:
            img = _augment_real_crop(img, random)
        bucket = rec["bucket"]
        tensor = preprocess_line_image(img, target_height=self.target_height, bucket_width=bucket)

        text = rec["text"]
        ctc_ids = self.vocab.encode(text, add_bos_eos=False)
        seq_ids = [BOS_ID] + ctc_ids + [EOS_ID]

        base_ids, cheitap_ids, mod_ids = self.vocab.encode_slots(text)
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
    """Groups indices by MSR width bucket, with optional balanced oversampling of real crops."""

    def __init__(
        self,
        bucket_ids: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
        real_flags: Optional[Sequence[bool]] = None,
        real_ratio: float = 0.0,
    ) -> None:
        self.bucket_ids = list(bucket_ids)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.real_flags = list(real_flags) if real_flags is not None else None
        self.real_ratio = float(real_ratio)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _epoch_indices(self, rng: random.Random) -> List[int]:
        if self.real_flags is None or not (0.0 < self.real_ratio < 1.0):
            return list(range(len(self.bucket_ids)))

        real_idxs = [i for i, is_r in enumerate(self.real_flags) if is_r]
        synth_idxs = [i for i, is_r in enumerate(self.real_flags) if not is_r]
        if not real_idxs or not synth_idxs:
            return list(range(len(self.bucket_ids)))

        # Oversample real crops evenly to hit exact real_ratio (e.g. 30% real + 70% synthetic replay)
        target_real = max(len(real_idxs), int(round(len(synth_idxs) * self.real_ratio / (1.0 - self.real_ratio))))
        sampled_real: List[int] = []
        while len(sampled_real) < target_real:
            pool = list(real_idxs)
            if self.shuffle:
                rng.shuffle(pool)
            need = target_real - len(sampled_real)
            sampled_real.extend(pool[:need])
        return synth_idxs + sampled_real

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups: Dict[int, List[int]] = {}
        for idx in self._epoch_indices(rng):
            groups.setdefault(self.bucket_ids[idx], []).append(idx)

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
        rng = random.Random(self.seed + self.epoch)
        groups: Dict[int, int] = {}
        for idx in self._epoch_indices(rng):
            b = self.bucket_ids[idx]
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
