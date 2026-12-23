import numpy as np
import pytest
import torch

from medunc import gradcam, models
from medunc.models import (
    MIN_DELTA, Classifier, TrainConfig, augment, class_weights, kept_epoch, normalize, predict, to_float, train,
)


@pytest.fixture(scope="module")
def net() -> Classifier:
    torch.manual_seed(0)
    return Classifier(n_classes=3, dropout=0.5, pretrained=False).eval()


def toy_images(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 64 x 64 images whose class is the brightness level (dark, mid, bright)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    x = (y[:, None, None, None] * 90 + rng.integers(0, 40, (n, 64, 64, 3))).astype(np.uint8)
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def test_shapes_and_dropout_only_in_training_mode(net):
    x, _ = toy_images(4)
    logits, feats = predict(net, x)
    assert logits.shape == (4, 3) and feats.shape == (4, 512)
    xb = normalize(to_float(x))
    with torch.no_grad():
        assert torch.allclose(net(xb), net(xb))  # eval: deterministic
        net.train()
        assert not torch.allclose(net(xb), net(xb))  # train: dropout active
        net.eval()


def test_augment_applies_one_of_the_eight_symmetries():
    x = torch.rand(6, 3, 8, 8)
    out = augment(x, torch.Generator().manual_seed(0), pad=0)
    for i in range(6):
        cands = [x[i].flip(*dims) if dims else x[i] for dims in [(), (1,), (2,), (1, 2)]]
        cands += [c.transpose(1, 2) for c in cands]
        assert any(torch.equal(out[i], c) for c in cands)
    shifted = augment(x, torch.Generator().manual_seed(1), pad=2)
    assert shifted.shape == x.shape


def test_class_weights_upweight_rare_classes():
    y = np.array([0] * 90 + [1] * 10)
    assert class_weights(y, 2, 0.0) is None
    w = class_weights(y, 2, 0.5).numpy()
    assert w[1] / w[0] == pytest.approx(3.0)
    assert w[y].mean() == pytest.approx(1.0)


def test_training_runs_and_keeps_the_best_checkpoint():
    torch.manual_seed(0)
    x, y = toy_images(48)
    xv, yv = toy_images(24, seed=1)
    m = Classifier(3, pretrained=False)
    state, hist = train(m, x, y, xv, yv, TrainConfig(max_epochs=2, batch_size=16, lr=1e-3), seed=0, log=lambda s: None)
    assert len(hist) == 2 and {"train_loss", "val_nll", "val_acc"} <= set(hist.columns)
    best = hist.val_nll[kept_epoch(hist.val_nll.tolist()) - 1]
    xx = predict(m, xv)[0]
    nll = torch.nn.functional.cross_entropy(torch.from_numpy(xx), yv).item()
    assert nll == pytest.approx(best, rel=1e-3)  # the model holds the kept epoch's weights
    assert set(state) == set(m.state_dict())


def test_kept_epoch_replays_the_min_delta_rule():
    assert kept_epoch([0.9, 0.7, 0.8]) == 2
    assert kept_epoch([0.9, 0.5, 0.5 - MIN_DELTA / 2]) == 2  # the lowest, but not by more than MIN_DELTA
    assert kept_epoch([0.9, 0.5, 0.5 - MIN_DELTA / 2, 0.5 - 2 * MIN_DELTA]) == 4  # measured against epoch 2
    assert kept_epoch([float("nan"), 0.7]) == 2
    with pytest.raises(ValueError):
        kept_epoch([float("nan"), float("nan")])


def scripted_training(monkeypatch, val_nll: list[float], patience: int = 3):
    """Train a tiny model while validation reports ``val_nll``; return the kept state, history and per-epoch weights."""
    snapshots, losses = [], iter(val_nll)

    def fake_evaluate(model, x, y, weight=None):
        snapshots.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        return next(losses), 0.5

    monkeypatch.setattr(models, "evaluate_nll", fake_evaluate)
    torch.manual_seed(0)
    x, y = toy_images(48)
    cfg = TrainConfig(max_epochs=len(val_nll), patience=patience, batch_size=16, lr=1e-3)
    state, hist = train(Classifier(3, pretrained=False), x, y, x, y, cfg, seed=0, log=lambda s: None)
    return state, hist, snapshots


def test_training_keeps_the_epoch_that_kept_epoch_reports(monkeypatch):
    # epoch 3 has the lowest validation NLL but beats epoch 2 by less than MIN_DELTA, so epoch 2's weights are kept
    state, hist, snaps = scripted_training(monkeypatch, [0.9, 0.5, 0.5 - MIN_DELTA / 2, 0.6])
    assert len(hist) == 4 and int(hist.val_nll.idxmin()) + 1 == 3
    k = kept_epoch(hist.val_nll.tolist())
    assert k == 2
    assert all(torch.equal(state[name], snaps[k - 1][name]) for name in state)
    assert not torch.equal(state["fc.weight"], snaps[2]["fc.weight"])


def test_training_stops_after_patience_epochs_without_improvement(monkeypatch):
    state, hist, snaps = scripted_training(monkeypatch, [0.9, 0.5, 0.6, 0.7, 0.4], patience=2)
    assert hist.epoch.tolist() == [1, 2, 3, 4]  # epoch 5 never runs
    assert all(torch.equal(state[name], snaps[1][name]) for name in state)


def test_training_with_nan_validation_loss_raises_a_clear_error(monkeypatch):
    with pytest.raises(ValueError, match="NaN at all 2 epochs"):
        scripted_training(monkeypatch, [float("nan")] * 2)


def test_gradcam_maps_and_randomisation(net):
    x, _ = toy_images(3)
    xb = normalize(to_float(x))
    target = torch.tensor([0, 1, 2])
    cam = gradcam.gradcam(net, xb, target, "layer3")
    assert cam.shape == (3, 4, 4) and (cam >= 0).all()
    up = gradcam.upsample(cam, 64)
    assert up.shape == (3, 64, 64) and np.all(up <= 1 + 1e-6)
    r = gradcam.randomized(net, ["fc", "layer4"])
    assert not torch.equal(r.fc.weight, net.fc.weight)
    assert torch.equal(r.backbone.layer3[0].conv1.weight, net.backbone.layer3[0].conv1.weight)
    blob = np.zeros((1, 64, 64))
    blob[0, 24:40, 24:40] = 1
    assert gradcam.centre_share(blob)[0] == pytest.approx(1.0)
    assert gradcam.centre_share(np.ones((1, 64, 64)))[0] == pytest.approx(0.25)
    a = np.arange(16.0).reshape(1, 4, 4)
    assert gradcam.rank_similarity(a, a)[0] == pytest.approx(1.0)
    assert gradcam.rank_similarity(a, -a)[0] == pytest.approx(-1.0)


def test_undefined_map_similarities_are_reported_not_counted_as_dissimilar():
    rng = np.random.default_rng(0)
    base = rng.random((4, 4, 4))
    other = np.stack([base[0], -base[1], np.zeros((4, 4)), base[3] ** 2])  # same ranks, reversed, all zero, same ranks
    rho = gradcam.rank_similarity(base, other)
    assert np.isnan(rho[2]) and rho[[0, 1, 3]] == pytest.approx([1, -1, 1])
    s = gradcam.similarity_summary(rho)
    assert s["compared"] == 3
    assert s["mean_spearman"] == pytest.approx(1 / 3) and s["median_spearman"] == pytest.approx(1.0)
    assert s["share_spearman_above_0_5"] == pytest.approx(2 / 3)  # 2 of 3 defined pairs, not 2 of 4 images
    empty = gradcam.similarity_summary(np.array([np.nan, np.nan]))
    assert empty["compared"] == 0 and np.isnan(empty["share_spearman_above_0_5"])
