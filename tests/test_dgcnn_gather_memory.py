import torch

from CGTC.models.dgcnn import _gather_bcn


def reference(x, idx):
    b, c, n = x.shape
    k = idx.shape[-1]
    points = x.transpose(1, 2).contiguous()
    return (
        torch.gather(
            points.unsqueeze(1).expand(b, n, n, c), 2, idx[..., None].expand(b, n, k, c)
        )
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def test_neighbor_gather_forward_and_duplicate_index_backward_equivalence():
    torch.manual_seed(123)
    a = torch.randn(2, 7, 19, dtype=torch.float64, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    idx = torch.randint(19, (2, 19, 5))
    weights = torch.randn(2, 7, 19, 5, dtype=torch.float64)
    expected = reference(a, idx)
    actual = _gather_bcn(b, idx)
    assert torch.equal(expected, actual)
    (expected.square() * weights).sum().backward()
    (actual.square() * weights).sum().backward()
    assert torch.allclose(a.grad, b.grad, rtol=1e-12, atol=1e-12)


def test_neighbor_gather_does_not_allocate_quadratic_backward_buffer():
    x = torch.randn(2, 16, 128, dtype=torch.float64, requires_grad=True)
    idx = torch.randint(128, (2, 128, 8))
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as p:
        _gather_bcn(x, idx).square().sum().backward()
    largest = max(e.cpu_memory_usage for e in p.events())
    assert largest < 2 * 1024 * 1024
