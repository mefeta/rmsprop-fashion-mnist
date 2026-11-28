import torch
import torch.nn.functional as F
from torch import nn

from src.model import FashionCNN, build_model, count_parameters, parameter_hash


def test_output_shape_and_raw_logits():
    model = build_model(0)
    out = model(torch.randn(5, 1, 28, 28))
    assert out.shape == (5, 10)
    assert isinstance(model.fc2, nn.Linear)  # last layer is linear: raw logits, no softmax
    assert not torch.allclose(out.sum(dim=1), torch.ones(5)), "outputs look like probabilities"


def test_parameter_count():
    # conv1 16*1*9+16 = 160, conv2 32*16*9+32 = 4,640, fc1 1568*64+64 = 100,416, fc2 64*10+10 = 650
    assert count_parameters(FashionCNN()) == 105_866


def test_same_seed_same_weights():
    assert parameter_hash(build_model(42)) == parameter_hash(build_model(42))
    assert parameter_hash(build_model(42)) != parameter_hash(build_model(123))


def test_build_model_leaves_global_random_state_alone():
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    build_model(1)
    assert torch.equal(torch.rand(3), expected)


def test_loss_backward_and_parameter_update():
    model = build_model(0)
    x, y = torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,))
    loss = F.cross_entropy(model(x), y)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    before = [p.detach().clone() for p in model.parameters()]
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert all(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
