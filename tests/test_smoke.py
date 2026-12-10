# Smoke test: instantiate the main reference SNN and run a forward pass on random data.
# No dataset or checkpoint is required. Run with: pytest tests/ -q
import torch

from spikegcf.models.reference_context_snn import ReferenceContextSNN


def test_forward_shapes():
    batch, length = 2, 5
    input_dims = (32, 24, 16)
    model = ReferenceContextSNN(
        input_dims=input_dims, num_classes=7, dim=32, layers=1, steps=2, heads=4
    )
    text = torch.randn(batch, length, input_dims[0])
    audio = torch.randn(batch, length, input_dims[1])
    visual = torch.randn(batch, length, input_dims[2])
    speakers = torch.zeros(batch, length, dtype=torch.long)
    mask = torch.ones(batch, length, dtype=torch.bool)

    out = model(text, audio, visual, speakers, mask)

    assert out["logits"].shape == (batch, length, 7)
    assert out["aux_logits"].shape[0] == batch
    assert torch.isfinite(out["logits"]).all()
