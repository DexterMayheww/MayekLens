"""Phase 1 tests: multi-font family balancing, legacy keymap, newsprint/MV profiles,
1-shot glyph-bank composer, real-crop TSV loader, 30/70 mixing sampler, and warm-start."""

from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

BUNDLED_NOTO = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansMeeteiMayek-Regular.ttf"


def test_legacy_keymap_translation_and_prebase_reorder():
    pytest.importorskip("cv2")
    from mayek_ocr.data.synth_printed import LegacyKeymap, RATHA99_FORBIDDEN_PASSTHROUGH, RATHA99_UNICODE_TO_LEGACY

    km = LegacyKeymap(
        unicode_to_legacy={
            "\uabc0": "k",   # ꯀ
            "\uabc3": "m",   # ꯃ
            "\uabe4": "i",   # ꯤ (Inap)
            "\uabe5": "a",   # ꯥ (Anap)
            "\uabea": "N",   # ꯪ (Nung)
        },
        pre_base_marks=("\uabe4",),
    )
    # Pre-base reorder: ꯃꯤ -> ꯤꯃ -> "im"; ꯀꯥꯪ -> "kaN"
    assert km.translate("ꯃꯤ ꯀꯥꯪ 2026") == "im kaN 2026"
    # Any unmapped native Meetei char returns None (never silently renders tofu)
    assert km.translate("ꯃꯤ ꯂ") is None

    # Audited Ratha99 keymap: maps all 56 native chars (including U+ABE2 -> '=') & blocks raw ASCII 0-9
    ratha = LegacyKeymap(RATHA99_UNICODE_TO_LEGACY, forbidden_passthrough=RATHA99_FORBIDDEN_PASSTHROUGH)
    assert ratha.translate("ꯉꯥꯏꯖꯒꯦ ꯅꯪꯇꯕꯨ ꯲꯰꯲꯶ ꯢ") == "ZkTcxl eIfqb 2026 ="
    assert ratha.translate("ꯃꯤꯇꯩ 2026") is None


def test_balanced_family_sampling_prevents_noto_dominance():
    pytest.importorskip("cv2")
    from mayek_ocr.data.synth_printed import FontSpec, infer_font_family, sample_balanced_font

    assert infer_font_family(Path("NotoSansMeeteiMayek-Black.ttf")) == "NotoSansMeeteiMayek"
    assert infer_font_family(Path("Eeyek-Regular.ttf")) == "Eeyek"
    assert infer_font_family(Path("RATHA99.TTF")) == "RATHA_Newspaper"
    assert infer_font_family(Path("rathayek.TTF")) == "Rathayek_MV"

    specs = [FontSpec(Path(f"NotoSansMeeteiMayek-{w}.ttf"), "NotoSansMeeteiMayek") for w in range(8)]
    specs.append(FontSpec(Path("Eeyek.ttf"), "Eeyek"))

    rng = random.Random(42)
    eeyek_hits = sum(1 for _ in range(1000) if sample_balanced_font(specs, rng).family == "Eeyek")
    assert 420 <= eeyek_hits <= 580, f"Expected ~50% Eeyek family share, got {eeyek_hits}/1000"


def test_render_all_five_profiles_including_newsprint_and_mv():
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    from mayek_ocr.data.synth_printed import PROFILE_NAMES, PROFILE_TO_DOMAIN, render_synthetic_line

    if not BUNDLED_NOTO.exists():
        pytest.skip("Bundled NotoSansMeeteiMayek-Regular.ttf not present.")

    rng = random.Random(123)
    cache = {}
    for prof in PROFILE_NAMES:
        img, dom = render_synthetic_line(
            text="ꯏꯪꯂꯤꯁ ꯃꯤꯇꯩ ꯃꯌꯦꯛ ꯲꯰꯲꯶",
            font_cache=cache,
            font_paths=[BUNDLED_NOTO],
            rng=rng,
            profile=prof,
            target_height=64,
            max_width=768,
        )
        assert dom == PROFILE_TO_DOMAIN[prof]
        assert img.mode == "RGB"
        assert img.height == 64
        assert 24 <= img.width <= 768


def test_glyph_bank_composer_end_to_end(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from mayek_ocr.data.glyph_bank_synth import (
        _filename_to_char,
        compose_glyph_bank_ink_mask,
        generate_glyph_bank_dataset,
        load_glyph_bank,
    )
    from mayek_ocr.unicode_grammar import MeeteiMayekVocab

    assert _filename_to_char("U_ABC0") == "\uabc0"
    assert _filename_to_char("ABC3_v2") == "\uabc3"

    # Synthesize a tiny 1-shot glyph bank on white paper (sheet_to_font.py format)
    bank_dir = tmp_path / "poknapham_style"
    bank_dir.mkdir()
    glyph_chars = ["\uabc3", "\uabc7", "\uabc0", "\uabe4", "\uabe9", "\uabe5", "\uabea", "\uabed"]
    for idx, ch in enumerate(glyph_chars):
        tile = np.full((64, 64), 255, dtype=np.uint8)
        cv2.circle(tile, (32, 32), 14 + (idx % 4), 20, thickness=4)
        cv2.imwrite(str(bank_dir / f"U_{ord(ch):04X}.png"), tile)

    bank = load_glyph_bank(bank_dir)
    assert len(bank) == len(glyph_chars)

    vocab = MeeteiMayekVocab()
    mask = compose_glyph_bank_ink_mask("ꯃꯤꯇꯩ ꯀꯥꯪ ꯀ꯭ꯃ", bank, vocab, random.Random(7), strict=True)
    assert mask is not None and mask.ndim == 2 and mask.max() > 150

    lines_file = tmp_path / "lines.txt"
    lines_file.write_text("ꯃꯤꯇꯩ ꯀꯥꯪ\nꯀ꯭ꯃ ꯃꯤꯇꯩ\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    manifest = generate_glyph_bank_dataset(lines_file, bank_dir, out_dir, max_lines=2, seed=9, save_qa_sheet=True)
    assert manifest.exists()
    assert (out_dir / "qa_contact_sheet.png").exists()
    recs = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 2


def test_real_tsv_loading_and_30_70_bucket_mixing(tmp_path: Path):
    pytest.importorskip("torch")
    from PIL import Image
    from mayek_ocr.data.dataset import BucketBatchSampler, DOMAIN_REAL_NEWSPAPER_MV, MeeteiLineDataset
    from mayek_ocr.unicode_grammar import MeeteiMayekVocab

    # Create 20 tiny synth images + 2 real TSV images
    synth_dir = tmp_path / "synth"
    (synth_dir / "images").mkdir(parents=True)
    mf_lines = []
    for i in range(20):
        p = synth_dir / "images" / f"{i:03d}.jpg"
        Image.new("RGB", (180, 64), (240, 240, 240)).save(p)
        mf_lines.append(f'{{"image": "images/{i:03d}.jpg", "text": "ꯃꯤꯇꯩ ꯃꯌꯦꯛ", "width": 180, "height": 64, "domain_id": 3}}')
    synth_mf = synth_dir / "manifest.jsonl"
    synth_mf.write_text("\n".join(mf_lines) + "\n", encoding="utf-8")

    real_dir = tmp_path / "real"
    (real_dir / "crops").mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (200, 64), (200, 195, 185)).save(real_dir / "crops" / f"r{i}.png")
    real_tsv = real_dir / "labels.tsv"
    real_tsv.write_text(
        "rel_path\tunicode_text\n"
        "# comment line\n"
        "crops/r0.png\tꯏꯪꯂꯤꯁ\n"
        "crops/r1.png\tꯃꯅꯤꯄꯨꯔ\n",
        encoding="utf-8",
    )

    vocab = MeeteiMayekVocab()
    ds = MeeteiLineDataset(synth_mf, vocab=vocab, real_tsv_path=real_tsv, augment_real=True)
    assert len(ds) == 22
    assert sum(ds.real_flags) == 2
    assert ds[20]["domain_id"] == DOMAIN_REAL_NEWSPAPER_MV

    sampler = BucketBatchSampler(
        ds.bucket_ids,
        batch_size=8,
        shuffle=True,
        real_flags=ds.real_flags,
        real_ratio=0.30,
    )
    epoch_idxs = [idx for batch in sampler for idx in batch]
    real_drawn = sum(1 for idx in epoch_idxs if ds.real_flags[idx])
    frac = real_drawn / len(epoch_idxs)
    assert 0.25 <= frac <= 0.35, f"Expected ~0.30 real fraction, got {frac:.3f}"


def test_warm_start_loads_weights_without_optimizer_state(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
    from mayek_ocr.training.train import load_warm_start_weights
    from mayek_ocr.unicode_grammar import MeeteiMayekVocab

    vocab = MeeteiMayekVocab()
    cfg = MayekFormerConfig(d_model=64, stem_channels=(16, 32, 48, 64), encoder_layers=1, encoder_heads=2, decoder_layers=1, decoder_heads=2, use_tps=False)
    m1 = MayekFormer2D(cfg, vocab)
    m2 = MayekFormer2D(cfg, vocab)

    ckpt_path = tmp_path / "week1_best.pt"
    torch.save({"epoch": 11, "best_acc": 0.9999, "model_state": m1.state_dict()}, ckpt_path)
    load_warm_start_weights(m2, ckpt_path, torch.device("cpu"))

    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)


def test_ratha99_split_legacy_runs_preserves_decimals_and_punctuation():
    pytest.importorskip("cv2")
    from mayek_ocr.data.synth_printed import LegacyKeymap, RATHA99_FORBIDDEN_PASSTHROUGH, RATHA99_UNICODE_TO_LEGACY

    ratha = LegacyKeymap(RATHA99_UNICODE_TO_LEGACY, forbidden_passthrough=RATHA99_FORBIDDEN_PASSTHROUGH)
    # Decimal Meetei number `꯵.꯵` + Cheikhei `꯫`: digits & Cheikhei stay legacy (True), `.` splits to Latin (False)
    runs = ratha.split_legacy_runs("꯵.꯵ ꯌꯨꯍꯥ꯫")
    assert runs is not None
    assert runs[0] == ("5", True)
    assert runs[1] == (".", False)
    assert runs[2][1] is True and runs[2][0].startswith("5 ") and runs[2][0].endswith("!")


def test_corpus_builder_v22_preserves_cheikhei_and_apun_unap_drills():
    from mayek_ocr.data.corpus_builder import (
        APUN_CHAR,
        CHEIKHEI_CHAR,
        UNAP_CHAR,
        _extract_lines_from_docs,
        generate_apun_unap_drills,
        generate_rare_orthographic_drills,
    )
    from mayek_ocr.unicode_grammar import MeeteiMayekVocab

    vocab = MeeteiMayekVocab()
    docs = [
        "ꯃꯅꯤꯄꯨꯔ ꯂꯩꯉꯥꯛ ꯏꯝꯐꯥꯜ꯫ ꯌꯨꯍꯥ ꯑꯗꯨ ꯉꯁꯤ ꯍꯥꯈꯤꯕꯅꯤ꯫ ꯃꯤꯌꯥꯝꯅ ꯆꯦꯛꯁꯤꯟ ꯊꯧꯔꯥꯡ ꯂꯧꯈꯠꯈꯤ꯫"
    ]
    extracted = _extract_lines_from_docs(docs, vocab, limit=50, seed=7)
    assert any(CHEIKHEI_CHAR in ln for ln in extracted), "Expected preserved Cheikhei in extracted lines"

    drills = generate_rare_orthographic_drills(vocab, count=120, seed=42)
    assert any("," in ln or ":" in ln or "(" in ln for ln in drills)
    assert any("." in ln for ln in drills)
    assert any("/" in ln for ln in drills)
    assert any(CHEIKHEI_CHAR in ln[:-1] for ln in drills), "Expected mid-line Cheikhei drills"

    apun_drills = generate_apun_unap_drills(vocab, count=60, seed=42)
    assert len(apun_drills) >= 50
    assert any((APUN_CHAR in ln and UNAP_CHAR in ln) for ln in apun_drills)


def test_til_confusable_drills_cover_til_lail_wai_khou_and_all_lonsums(tmp_path: Path):
    from mayek_ocr.data.corpus_builder import (
        KHOU_CHAR,
        LAI_LONSUM_CHAR,
        TIL_CHAR,
        WAI_CHAR,
        build_ocr_corpus,
        generate_til_confusable_drills,
    )
    from mayek_ocr.unicode_grammar import LONSUM_MAYEK, MeeteiMayekVocab

    vocab = MeeteiMayekVocab()
    drills = generate_til_confusable_drills(vocab, count=200, seed=2042)
    assert len(drills) >= 180
    for ln in drills:
        ok, err = vocab.validate_orthotactics(ln)
        assert ok, f"Invalid orthotactics in til drill: {ln!r} ({err})"

    assert any((TIL_CHAR + LAI_LONSUM_CHAR) in ln and WAI_CHAR in ln for ln in drills)
    assert any(TIL_CHAR in ln and KHOU_CHAR in ln for ln in drills)
    joined = "\n".join(drills)
    for lonsum_ch, _ in LONSUM_MAYEK:
        assert (TIL_CHAR + lonsum_ch) in joined, f"Missing Til + {lonsum_ch!r} drill"

    train_p, val_p = build_ocr_corpus(
        tmp_path / "corpus",
        target_train=120,
        target_val=30,
        rare_drill_ratio=0.18,
        apun_unap_ratio=0.09,
        til_drill_ratio=0.15,
        use_hf=False,
        seed=42,
    )
    train_lines = train_p.read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 120
    assert any((TIL_CHAR + LAI_LONSUM_CHAR) in ln for ln in train_lines)


def test_confusable_loss_and_diagnostic_alignment():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from diagnose_confusables import align_confusions

    st = align_confusions("ꯇꯥꯏꯇꯜ ꯇꯥꯈꯤ ꯋꯥꯔꯤ", "ꯇꯥꯏꯋ ꯈꯥꯇꯤ ꯇꯜꯥꯔꯤ")
    assert st["til_lail_to_wai"] == 1
    assert st["til_to_khou"] == 1
    assert st["khou_to_til"] == 1
    assert st["wai_to_til_lail"] == 1

    torch = pytest.importorskip("torch")
    from mayek_ocr.training.losses import MayekMultiTaskLoss
    from mayek_ocr.unicode_grammar import BOS_ID, EOS_ID, MeeteiMayekVocab

    vocab = MeeteiMayekVocab()
    crit = MayekMultiTaskLoss(vocab)
    assert bool(crit.has_confusable[vocab.token_to_id["ꯇ"]])
    assert bool(crit.has_confusable[vocab.token_to_id["ꯈ"]])
    assert bool(crit.has_confusable[vocab.token_to_id["ꯋ"]])
    assert bool(crit.has_confusable[vocab.token_to_id["ꯜ"]])

    ids = [BOS_ID] + vocab.encode("ꯇꯥꯏꯇꯜ ꯇꯥꯈꯤ ꯋꯥꯔꯤ ꯈꯪꯂꯤ") + [EOS_ID]
    seq = torch.tensor([ids, ids], dtype=torch.long)
    corrupted, target, mode, mask = crit.make_refine_inputs(seq, step=0)
    assert mode == "bidirectional"
    assert corrupted.shape == seq.shape
    assert target.shape == seq.shape
    assert mask is not None and bool(mask.any())
