"""EMA of the label-free model's weights (labelfree_ema; ema_decay)."""

from __future__ import annotations

import inspect

import pytest

from bfs2.training import labelfree_trainer
from bfs2.training.labelfree_recipe import build_train_labelfree_command
from bfs2.types.requests import LabelFreeTrainingRequest


@pytest.fixture
def torch():
    """torch, or a skip: the CI environment has none, and only the shadow model itself needs it."""
    return pytest.importorskip("torch")


def _set(torch, model, value: float) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(value)


@pytest.mark.unit
def test_make_ema_first_update_copies_then_each_update_is_d_ema_plus_1_minus_d_weights(torch):
    from bfs2.training.labelfree_ema import make_ema

    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    d = 0.9
    ema = make_ema(model, d)
    w0 = [p.detach().clone() for p in model.parameters()]
    ema.update_parameters(model)  # first update: a copy
    for e, w in zip(ema.module.parameters(), w0, strict=True):
        assert torch.equal(e, w)
    expected = w0
    for value in (1.0, -2.0, 0.5):
        _set(torch, model, value)
        ema.update_parameters(model)
        expected = [d * e + (1 - d) * value for e in expected]
        for e, x in zip(ema.module.parameters(), expected, strict=True):
            torch.testing.assert_close(e, x, rtol=1e-6, atol=1e-7)


@pytest.mark.unit
def test_make_ema_is_an_independent_copy_until_updated(torch):
    from bfs2.training.labelfree_ema import make_ema

    model = torch.nn.Linear(2, 2)
    ema = make_ema(model, 0.99)
    before = [p.detach().clone() for p in ema.module.parameters()]
    _set(torch, model, 7.0)
    for e, b in zip(ema.module.parameters(), before, strict=True):
        assert torch.equal(e, b)
    assert not ema.module.training


@pytest.mark.unit
@pytest.mark.parametrize("decay", [0.0, 1.0, -0.1, 1.5])
def test_make_ema_refuses_a_decay_outside_0_1(torch, decay):
    from bfs2.training.labelfree_ema import make_ema

    with pytest.raises(ValueError, match="ema_decay"):
        make_ema(torch.nn.Linear(1, 1), decay)


def _request(tmp_path, **kw):
    base = {"project_dirs": [tmp_path / "p"], "base_ckpt": tmp_path / "b.ckpt", "output_dir": tmp_path / "o"}
    return LabelFreeTrainingRequest(**base, **kw)


@pytest.mark.unit
def test_request_ema_is_off_by_default_and_validated(tmp_path):
    assert _request(tmp_path).ema_decay == 0.0
    assert _request(tmp_path, ema_decay=0.999446).ema_decay == 0.999446
    for bad in (1.0, -0.5):
        with pytest.raises(ValueError, match="ema_decay"):
            _request(tmp_path, ema_decay=bad)


@pytest.mark.unit
def test_recipe_replays_ema_decay_only_when_used(tmp_path):
    assert "--ema-decay" not in build_train_labelfree_command(_request(tmp_path))
    assert "--ema-decay 0.999446" in build_train_labelfree_command(_request(tmp_path, ema_decay=0.999446))


@pytest.mark.unit
def test_cli_train_labelfree_passes_ema_decay(tmp_path, monkeypatch):
    import bfs2.cli as cli

    seen: list[LabelFreeTrainingRequest] = []

    class _Result:
        success = True

    monkeypatch.setattr(cli, "run_labelfree_training", lambda request, **_k: seen.append(request) or _Result())
    monkeypatch.setattr(cli, "_print_result", lambda *a, **k: None)
    kw = {"dataset_dirs": str(tmp_path), "init": "scratch", "output_dir": str(tmp_path / "o")}
    assert cli.BFS2CLI().train_labelfree(**kw) == 0
    assert cli.BFS2CLI().train_labelfree(**kw, ema_decay=0.999446) == 0
    assert [r.ema_decay for r in seen] == [0.0, 0.999446]


@pytest.mark.unit
def test_finetune_labelfree_wires_the_ema_into_steps_selection_snapshots_and_the_saved_weights():
    """Full training needs a GPU, so this pins the wiring in the source: the shadow is updated after BOTH optimizer-step
    sites; the held-out loss, the best-epoch weights and the epoch snapshots read it; the raw weights are scored on the
    same held-out set beside it; and without a held-out set the shadow's weights are saved."""
    src = inspect.getsource(labelfree_trainer.finetune_labelfree)
    lines = [line.strip() for line in src.splitlines()]
    step = [  # the scale read before the step, the shadow updated after the scaler's update
        "_scale_before = scaler.get_scale() if ema is not None else 0.0",
        "scaler.step(optimizer)",
        "scaler.update()",
        "if ema is not None:",
        "update_ema_after_step(ema, _unwrapped_model, scaler, _scale_before)",
    ]
    sites = [i for i, line in enumerate(lines) if line == step[1]]
    assert len(sites) == 2
    assert all(lines[i - 1 : i + 4] == step for i in sites)
    assert "eval_model = ema.module if ema is not None else model" in src
    assert "_best_core = ema.module if ema is not None else _unwrapped_model" in src
    assert "snap_core = (ema.module if ema is not None else _unwrapped_model).backbone" in src
    assert "core.backbone.load_state_dict(ema.module.backbone.state_dict())" in src


class _Scaler:
    """A GradScaler as the trainer reads it: ``get_scale()`` after ``update()``."""

    def __init__(self, scale: float):
        self.scale = scale

    def get_scale(self) -> float:
        return self.scale


@pytest.mark.unit
@pytest.mark.parametrize(
    ("scale_before", "scale_after", "updated"),
    [
        (65536.0, 65536.0, True),  # a step taken
        (65536.0, 131072.0, True),  # a step taken, and the scale grown after a run of finite steps
        (65536.0, 32768.0, False),  # a non-finite gradient: the scaler skipped the optimizer and halved its scale
        (1.0, 1.0, True),  # a disabled scaler (bf16 autocast) never skips
    ],
)
def test_update_ema_after_step_skips_the_step_the_scaler_skipped(torch, scale_before, scale_after, updated):
    from bfs2.training.labelfree_ema import make_ema, update_ema_after_step

    model = torch.nn.Linear(2, 1)
    ema = make_ema(model, 0.5)
    ema.update_parameters(model)  # the first update copies
    with torch.no_grad():
        model.weight.add_(1.0)
    before = ema.module.weight.clone()
    update_ema_after_step(ema, model, _Scaler(scale_after), scale_before)
    assert (not torch.equal(ema.module.weight, before)) is updated


@pytest.mark.unit
def test_extra_held_out_passes_leave_the_training_stream_as_the_held_out_loss_left_it():
    """The held-out loss draws its tile orders from the trainer's rng and advances an l1_msssim loss's warm-up count,
    as it does without any option. Everything scored after it (held-out copies, the raw weights beside the EMA) is
    extra, so both are read AFTER the held-out loss and put back after the extras: read any earlier, they would undo
    the held-out loss's own draws and every later epoch would train differently from a run without the options.
    The extras themselves start from the count read BEFORE the held-out loss (the next test)."""
    src = inspect.getsource(labelfree_trainer.finetune_labelfree)
    order = [
        '_loss_step_before = getattr(loss_fn, "_step", None)',
        "_held_out = _held_out_loss(eval_model, staging.test_pairs)",
        "_rng_state = rng.bit_generator.state",
        '_loss_step = getattr(loss_fn, "_step", None)',
        "_held_out_loss(eval_model, _cpairs, _loss_step_before)",
        "_raw_held_out = _held_out_loss(model, staging.test_pairs, _loss_step_before)",
        "rng.bit_generator.state = _rng_state",
        "loss_fn._step = _loss_step",
    ]
    at = [src.index(text) for text in order]
    assert at == sorted(at)
    assert all(src.count(text) == 1 for text in order)


@pytest.mark.unit
def test_every_extra_held_out_pass_starts_from_the_warm_up_count_the_held_out_loss_started_from():
    """An l1_msssim loss ramps its SSIM weight by counting calls, evaluation calls included. A copy or the raw weights
    scored after the held-out set would otherwise be scored further up the ramp: the same prediction would get a
    different loss, and the mean over copies that selects the checkpoint would mix the two."""
    src = inspect.getsource(labelfree_trainer.finetune_labelfree)
    assert src.index("loss_fn._step = loss_step\n") < src.index(
        "for _pair, stack_in, stack_tgt in _StackPrefetcher(pairs):"
    )
    assert src.count("_held_out_loss(") == 4  # the helper, the held-out set, each copy, the raw weights
