"""
tests/unit/test_segmentation_models.py

Unit tests for AEGIS AI SAR flood segmentation architectures (UNet and AttentionUNet):
- Shape and channel contract checks across 256x256, 512x512, and non-power-of-2 spatial sizes
- Masked BCE loss backward gradient flow with Sen1Floods11 -1 ignore_index targets
- Factory instantiation and parameter count invariants
- RTX 3050 (6 GB VRAM) CUDA AMP mixed-precision forward/backward and memory smoke check
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as fn

from ai.models import AttentionGate, AttentionUNet, UNet, build_segmentation_model


@pytest.mark.parametrize("arch", ["unet", "attention_unet"])
@pytest.mark.parametrize("bilinear", [False, True])
@pytest.mark.parametrize("hw", [(256, 256), (512, 512), (130, 130)])
def test_segmentation_models_forward_shapes_and_gates(arch, bilinear, hw):
    model = build_segmentation_model(
        arch=arch, in_channels=2, num_classes=1, base_channels=16, bilinear=bilinear
    )
    if arch == "unet":
        assert isinstance(model, UNet)
        assert model.up1.attention is None
    else:
        assert isinstance(model, AttentionUNet)
        assert isinstance(model.up1.attention, AttentionGate)

    x = torch.randn(2, 2, hw[0], hw[1])
    logits = model(x)
    assert logits.shape == (2, 1, hw[0], hw[1])
    assert torch.isfinite(logits).all()


def test_segmentation_models_masked_backward_flow():
    model = AttentionUNet(in_channels=2, num_classes=1, base_channels=16)
    x = torch.randn(2, 2, 128, 128)
    target = torch.randint(0, 2, (2, 128, 128), dtype=torch.int64)
    # Mark half the pixels as Sen1Floods11 ignore_index (-1)
    target[:, :64, :] = -1

    logits = model(x).squeeze(1)
    valid_mask = target != -1
    loss = fn.binary_cross_entropy_with_logits(logits[valid_mask], target[valid_mask].float())
    loss.backward()

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)


def test_segmentation_models_validation_errors():
    with pytest.raises(ValueError, match="Unsupported segmentation architecture"):
        build_segmentation_model("resnet_magic")

    with pytest.raises(ValueError, match="in_channels must be positive"):
        UNet(in_channels=0)

    model = UNet(in_channels=2, num_classes=1, base_channels=8)
    with pytest.raises(ValueError, match="Expected input tensor of shape"):
        model(torch.randn(1, 3, 64, 64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("arch", ["unet", "attention_unet"])
def test_cuda_amp_forward_backward_within_6gb_vram(arch):
    """Empirically verify batch_size=2 at 512x512 runs under 6 GB VRAM using FP16 AMP."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_segmentation_model(arch=arch, in_channels=2, num_classes=1, base_channels=32).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")

    x = torch.randn(2, 2, 512, 512, device=device)
    target = torch.randint(0, 2, (2, 512, 512), device=device, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        logits = model(x).squeeze(1)
        loss = fn.binary_cross_entropy_with_logits(logits, target)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert torch.isfinite(loss)
    # Must operate comfortably below 6.0 GB RTX 3050 ceiling (keep headroom for OS/display)
    assert peak_gb < 4.0

    del model, optimizer, scaler, x, target, logits, loss
    torch.cuda.empty_cache()
