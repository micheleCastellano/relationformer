from types import SimpleNamespace

import torch

from models.ops.functions import ms_deform_attn_func


def test_backward_accepts_noncontiguous_gradient(monkeypatch):
    seen = []

    def backward(value, shapes, starts, locations, weights, grad_output, step):
        seen.append(grad_output.is_contiguous())
        return torch.zeros_like(value), torch.zeros_like(locations), torch.zeros_like(weights)

    monkeypatch.setattr(ms_deform_attn_func, 'MSDA', SimpleNamespace(
        ms_deform_attn_forward=lambda *args: torch.ones(2, 2),
        ms_deform_attn_backward=backward,
    ))
    value = torch.ones(2, 2, requires_grad=True)
    locations = torch.ones(1, requires_grad=True)
    weights = torch.ones(1, requires_grad=True)
    shapes = torch.tensor([[2, 2]])
    starts = torch.tensor([0])

    output = ms_deform_attn_func.MSDeformAttnFunction.apply(value, shapes, starts, locations, weights, 1)
    output.sum().backward()

    assert seen == [True]
