"""experiments.eval.translate: the table that reads a predicted target back to brightness, and the padding of
the templates."""
import torch

from experiments.eval.translate import read_back, stack_templates


def test_read_back_finds_the_nearest_brightness():
    x = torch.linspace(-2.0, 2.0, 401)
    table = torch.stack([torch.sin(x), torch.cos(x)], -1)  # one brightness, one target
    want = torch.tensor([[-1.5, 0.0, 0.7], [1.9, -0.3, 0.25]])
    pred = torch.stack([torch.sin(want), torch.cos(want)], -1) + 1e-4
    got = read_back(pred, x, table, chunk=4)
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=0.011)


def test_stack_templates_pads_to_the_longest():
    pool = [(torch.ones(3, 2), torch.arange(6.0).reshape(2, 3), torch.full((3,), 0.1)),
            (2 * torch.ones(5, 2), torch.arange(10.0).reshape(2, 5), torch.full((5,), 0.2))]
    values, positions, pad, sigma = stack_templates(pool, [1, 0, 0])
    assert values.shape == (3, 5, 2) and positions.shape == (3, 2, 5)
    assert pad.tolist() == [[False] * 5, [False] * 3 + [True] * 2, [False] * 3 + [True] * 2]
    assert float(values[1, 2, 0]) == 1.0 and float(values[1, 3, 0]) == 0.0
    assert torch.equal(positions[0], pool[1][1]) and torch.equal(positions[2, :, :3], pool[0][1])
    assert torch.allclose(sigma[0], torch.full((5,), 0.2))
