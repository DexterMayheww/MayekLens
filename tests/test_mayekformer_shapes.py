"""Automated shape, gradient, TPS identity, GRL sign-flip, and param-budget tests for MayekFormer-2D v2.

Runs on Colab GPU/CPU (automatically skipped on ultra-lightweight local Python environments without torch).
"""

from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mayek_ocr.models.heads import grad_reverse
from mayek_ocr.models.mayekformer import MayekFormer2D, MayekFormerConfig
from mayek_ocr.models.tps_rectifier import ZeroInitTPSRectifier
from mayek_ocr.training.losses import MayekMultiTaskLoss
from mayek_ocr.unicode_grammar import BOS_ID, EOS_ID, MeeteiMayekVocab


def test_parameter_budget_under_25m():
    vocab = MeeteiMayekVocab()
    model = MayekFormer2D(MayekFormerConfig(use_tps=True), vocab)
    counts = model.count_parameters()
    assert counts["total"] <= 25_000_000, f"Too large: {counts['total']}"
    assert counts["fast_ctc"] < counts["total"]


@pytest.mark.parametrize("width", [128, 256, 384, 512, 768])
def test_dynamic_msr_widths_forward(width: int):
    vocab = MeeteiMayekVocab()
    model = MayekFormer2D(MayekFormerConfig(use_tps=True, encoder_layers=2, decoder_layers=1), vocab)
    model.eval()

    x = torch.randn(2, 3, 64, width)
    seq = torch.tensor([[BOS_ID, 5, 6, 7, EOS_ID], [BOS_ID, 8, 9, EOS_ID, 1]], dtype=torch.long)
    out = model(x, refine_input_ids=seq, refine_mode="bidirectional", grl_lambda=0.2, return_aux=True)

    assert out["grid_2d"].shape == (2, 4, width // 4, 384)
    assert out["ctc_logits"].shape == (2, width // 4, vocab.vocab_size)
    assert out["slot_base_logits"].shape == (2, width // 4, vocab.base_vocab_size)
    assert out["slot_cheitap_logits"].shape == (2, width // 4, vocab.cheitap_vocab_size)
    assert out["slot_mod_logits"].shape == (2, width // 4, vocab.mod_vocab_size)
    assert out["refine_logits"].shape == (2, 5, vocab.vocab_size)
    assert out["domain_logits"].shape == (2, 8)


def test_zero_init_tps_is_exact_identity():
    tps = ZeroInitTPSRectifier(in_channels=3, num_fiducials=16)
    x = torch.randn(2, 3, 64, 256)
    tps.set_warmup_alpha(0.0)
    y0, reg0 = tps(x)
    assert torch.allclose(y0, x, atol=1e-6)
    assert float(reg0.item()) == 0.0

    # Even with alpha=1.0 at step 0 (zero-initialized weights), rectified output closely matches x
    tps.set_warmup_alpha(1.0)
    y1, _ = tps(x)
    assert torch.allclose(y1, x, atol=1e-3)


def test_grl_reverses_gradient_sign():
    x = torch.ones(4, 16, requires_grad=True)
    y = grad_reverse(x, lambd=0.5)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))


def test_fast_ctc_and_ultra_refine_inference_and_loss_backward():
    vocab = MeeteiMayekVocab()
    model = MayekFormer2D(MayekFormerConfig(use_tps=False, encoder_layers=2, decoder_layers=1), vocab)
    crit = MayekMultiTaskLoss(vocab)

    x = torch.randn(2, 3, 64, 256)
    ids0 = vocab.encode("ꯃꯤꯇꯩ")
    ids1 = vocab.encode("ꯏꯝꯐꯥꯜ")
    b0, c0, m0 = vocab.encode_slots("ꯃꯤꯇꯩ")
    b1, c1, m1 = vocab.encode_slots("ꯏꯝꯐꯥꯜ")
    seq_ids = torch.tensor(
        [
            [BOS_ID] + ids0 + [EOS_ID, 1, 1],
            [BOS_ID] + ids1 + [EOS_ID],
        ],
        dtype=torch.long,
    )
    batch = {
        "ctc_targets": torch.tensor(ids0 + ids1, dtype=torch.long),
        "ctc_lengths": torch.tensor([len(ids0), len(ids1)], dtype=torch.long),
        "base_targets": torch.tensor([v for v in b0 if v > 0] + [v for v in b1 if v > 0], dtype=torch.long),
        "base_lengths": torch.tensor([sum(v > 0 for v in b0), sum(v > 0 for v in b1)], dtype=torch.long),
        "cheitap_targets": torch.tensor([v for v in c0 if v > 0] + [v for v in c1 if v > 0], dtype=torch.long),
        "cheitap_lengths": torch.tensor([sum(v > 0 for v in c0), sum(v > 0 for v in c1)], dtype=torch.long),
        "mod_targets": torch.tensor([v for v in m0 if v > 0] + [v for v in m1 if v > 0], dtype=torch.long),
        "mod_lengths": torch.tensor([sum(v > 0 for v in m0), sum(v > 0 for v in m1)], dtype=torch.long),
        "domain_ids": torch.tensor([0, 1], dtype=torch.long),
    }

    for step in range(4):
        ref_in, ref_tgt, ref_mode, ref_mask = crit.make_refine_inputs(seq_ids, step=step)
        out = model(x, refine_input_ids=ref_in, refine_mode=ref_mode, grl_lambda=0.1, return_aux=True)
        loss, metrics = crit(out, batch, ref_tgt, ref_mask)
        assert torch.isfinite(loss)
        loss.backward()
        model.zero_grad()

    model.eval()
    t_fast, _, _ = model.predict_fast_ctc(x)
    t_ultra, confs = model.predict_ultra_refine(x)
    assert len(t_fast) == 2 and len(t_ultra) == 2 and len(confs) == 2
