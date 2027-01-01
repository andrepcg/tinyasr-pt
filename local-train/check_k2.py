"""Does the k2 built here work, and does its loss on the card equal its loss on the processor and torchaudio's?"""
import k2
import k2.version
import torch
import torchaudio

print("k2", k2.version.__version__, k2.version.__git_sha1__[:8], "with_cuda", k2.with_cuda, "torch", torch.__version__, k2.__file__)
assert k2.with_cuda
torch.manual_seed(1)
N, T, U, V, R = 4, 120, 30, 500, 5
boundary = torch.zeros(N, 4, dtype=torch.int64)
boundary[:, 2] = torch.tensor([30, 25, 12, 5])
boundary[:, 3] = torch.tensor([120, 110, 80, 40])
symbols = torch.randint(1, V, (N, U))
am0, lm0 = torch.randn(N, T, V), torch.randn(N, U + 1, V)
logits0 = torch.randn(N, T, R, V)


def losses(dev, ranges=None):
    am, lm = am0.clone().to(dev).requires_grad_(), lm0.clone().to(dev).requires_grad_()
    logits = logits0.clone().to(dev).requires_grad_()
    b, y = boundary.to(dev), symbols.to(dev)
    simple, (px, py) = k2.rnnt_loss_smoothed(lm=lm, am=am, symbols=y, termination_symbol=0, lm_only_scale=.25,
                                             am_only_scale=.0, boundary=b, reduction="sum", return_grad=True)
    own = k2.get_rnnt_prune_ranges(px_grad=px, py_grad=py, boundary=b, s_range=R)
    ranges = own if ranges is None else ranges.to(dev)
    a2, l2 = k2.do_rnnt_pruning(am=am, lm=lm, ranges=ranges)
    pruned = k2.rnnt_loss_pruned(logits=logits + a2 + l2, symbols=y, ranges=ranges, termination_symbol=0, boundary=b, reduction="sum")
    (simple + pruned).backward()
    return simple.item(), pruned.item(), own.cpu(), [x.grad.cpu() for x in (am, lm, logits)]


c = losses("cpu")
g = losses("cuda", c[2])  # the same windows on both: on random input a few are ties, decided by rounding
print("simple loss  cpu %.4f  cuda %.4f" % (c[0], g[0]))
print("pruned loss  cpu %.4f  cuda %.4f" % (c[1], g[1]))
print("prune windows that differ:", (c[2] != g[2]).any(-1).sum().item(), "of", N * T)
for name, x, y in zip(("am", "lm", "logits"), c[3], g[3]):
    assert torch.isfinite(y).all() and y.abs().sum() > 0
    print(f"grad {name}: largest {x.abs().max():.4f}, largest cpu-cuda difference {(x - y).abs().max():.2e}")
    assert (x - y).abs().max() < 2e-4 * max(1, x.abs().max())
assert abs(c[0] / g[0] - 1) < 1e-5 and abs(c[1] / g[1] - 1) < 1e-5

full = torch.randn(N, T, U + 1, V)
ours = [k2.rnnt_loss(logits=full.to(d), symbols=symbols.to(d), termination_symbol=0, boundary=boundary.to(d), reduction="sum").item() for d in ("cpu", "cuda")]
ref = torchaudio.functional.rnnt_loss(full, symbols.int(), boundary[:, 3].int(), boundary[:, 2].int(), blank=0, reduction="sum").item()
print("full loss  k2 cpu %.4f  k2 cuda %.4f  torchaudio %.4f" % (*ours, ref))
assert all(abs(x / ref - 1) < 1e-5 for x in ours)

x0 = torch.linspace(-20, 20, 100001)
for name, off, k in (("l", 4.0, .035), ("r", 1.0, .313261687)):
    want = torch.logaddexp(torch.zeros(()), x0 - off) - .08 * x0 - k
    deriv = torch.sigmoid(x0 - off) - .08
    for dev in ("cpu", "cuda"):
        y = getattr(k2, f"swoosh_{name}_forward")(x0.to(dev)).cpu()
        y2, d = (t.cpu() for t in getattr(k2, f"swoosh_{name}_forward_and_deriv")(x0.to(dev)))
        x = x0.clone().to(dev).requires_grad_()
        y3 = getattr(k2, f"swoosh_{name}")(x)
        y3.sum().backward()
        err = max((t - want).abs().max().item() for t in (y, y2, y3.detach().cpu()))
        print(f"swoosh_{name} {dev}: value error {err:.1e}, deriv error {(d - deriv).abs().max():.1e}, autograd deriv error {(x.grad.cpu() - deriv).abs().max():.1e}")
        assert err < 1e-4 and (d - deriv).abs().max() < 1e-3
r = k2.RaggedTensor([[1, 2], [3]]).to("cuda:0")
print("ragged on", r.device, r.shape.row_splits(1).tolist(), r.pad(mode="constant", padding_value=0).tolist())
print("all checks passed")
