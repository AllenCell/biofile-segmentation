"""Tests for label-free compartment selection (torch-free, runs in CI)."""

from __future__ import annotations

import pytest

from bfs2.preprocessing.label_free_selection import select_models_to_run


def _models():
    # The filter is type-agnostic; sentinel values stand in for LabelFreeConfig.
    return {"nuclei": object(), "cell": object()}


@pytest.mark.unit
def test_both_returns_all_models():
    models = _models()
    assert select_models_to_run(models, "both") == models


@pytest.mark.unit
def test_nuclei_only_drops_cell():
    assert set(select_models_to_run(_models(), "nuclei")) == {"nuclei"}


@pytest.mark.unit
def test_cell_only_drops_nuclei():
    assert set(select_models_to_run(_models(), "cell")) == {"cell"}


@pytest.mark.unit
def test_case_and_whitespace_insensitive():
    assert set(select_models_to_run(_models(), "  Nuclei ")) == {"nuclei"}


@pytest.mark.unit
def test_falsey_or_all_selection_runs_all():
    models = _models()
    assert select_models_to_run(models, "") == models
    assert select_models_to_run(models, None) == models
    assert select_models_to_run(models, "both") == models
    assert select_models_to_run(models, "all") == models


@pytest.mark.unit
def test_unknown_selection_raises():
    with pytest.raises(ValueError, match="Valid values"):
        select_models_to_run(_models(), "bogus")
    with pytest.raises(ValueError):
        select_models_to_run(_models(), "nucleus")  # typo


@pytest.mark.unit
def test_single_discovered_model():
    models = {"nuclei": object()}
    assert set(select_models_to_run(models, "cell")) == set()
    assert set(select_models_to_run(models, "nuclei")) == {"nuclei"}


# ---------------------------------------------------------------------------
# _embedded_dynunet_config — prefer the checkpoint's own architecture
# ---------------------------------------------------------------------------


class TestEmbeddedDynunetConfig:
    """Tests for reading the exact architecture out of a checkpoint."""

    @staticmethod
    def _cfg(**over):
        cfg = {
            "_target_": "monai.networks.nets.DynUNet",
            "spatial_dims": 3,
            "in_channels": 1,
            "out_channels": 1,
            "strides": [1, 2, 2, 1, 2],  # deliberately NOT the derived [1, 2, 2, 2, 2]
            "kernel_size": [3, 3, 3, 3, 3],
            "upsample_kernel_size": [2, 2, 2, 2],
            "res_block": True,
        }
        cfg.update(over)
        return cfg

    @pytest.mark.unit
    def test_returns_the_embedded_kwargs_without_target(self):
        """Test that the embedded config is returned as DynUNet kwargs."""
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        got = _embedded_dynunet_config({"hyper_parameters": {"backbone": self._cfg()}})
        assert got is not None
        assert "_target_" not in got
        assert got["strides"] == [1, 2, 2, 1, 2]
        assert got["spatial_dims"] == 3 and got["res_block"] is True

    @pytest.mark.unit
    def test_preserves_strides_that_shape_derivation_cannot_recover(self):
        """Test the reason this function exists: strides are invisible in a state_dict.

        `_derive_dynunet_config_from_ckpt` must assume `[1] + [2] * (n - 1)`. A model trained with
        any other stride pattern has IDENTICAL state_dict keys and shapes, so a wrong guess loads
        cleanly under `strict=True` and only fails later inside `forward`. The embedded config is
        the only way to recover it.
        """
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        embedded = _embedded_dynunet_config({"hyper_parameters": {"backbone": self._cfg()}})
        derived_assumption = [1] + [2] * (len(embedded["strides"]) - 1)
        assert embedded["strides"] != derived_assumption

    @pytest.mark.unit
    def test_drops_deep_supervision(self):
        """Test that deep_supervision is dropped: those heads are stripped from saved weights."""
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        got = _embedded_dynunet_config(
            {"hyper_parameters": {"backbone": self._cfg(deep_supervision=True)}}
        )
        assert got is not None and "deep_supervision" not in got

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "ckpt",
        [
            {},
            {"hyper_parameters": {}},
            {"hyper_parameters": None},
            {"hyper_parameters": {"backbone": None}},
            {"hyper_parameters": {"inference_args": {"roi_size": [16, 256, 256]}}},
        ],
        ids=["no-hp", "empty-hp", "none-hp", "none-backbone", "inference-args-only"],
    )
    def test_returns_none_when_absent_so_the_caller_can_derive(self, ckpt):
        """Test that a checkpoint without the config yields None rather than raising."""
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        assert _embedded_dynunet_config(ckpt) is None

    @pytest.mark.unit
    def test_returns_none_for_a_non_dynunet_backbone(self):
        """Test that another backbone falls through; shape-derivation cannot help there either."""
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        cfg = self._cfg(_target_="cyto_dl.nn.ZAwareDynUNet")
        assert _embedded_dynunet_config({"hyper_parameters": {"backbone": cfg}}) is None

    @pytest.mark.unit
    def test_accepts_an_omegaconf_node(self):
        """Test that a hydra/OmegaConf node is converted to a plain dict."""
        OmegaConf = pytest.importorskip("omegaconf").OmegaConf
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        node = OmegaConf.create(self._cfg())
        got = _embedded_dynunet_config({"hyper_parameters": {"backbone": node}})
        assert got is not None and got["strides"] == [1, 2, 2, 1, 2]
        assert isinstance(got, dict)

    @pytest.mark.unit
    def test_finds_the_config_when_hyper_parameters_itself_is_a_dictconfig(self):
        """Test a DictConfig `hyper_parameters`, not just a DictConfig `backbone`.

        `isinstance(DictConfig, dict)` is False, so testing the container type before indexing it
        would silently skip an embedded config that IS present — and silently falling back to
        shape-derivation is the exact failure this function exists to prevent.
        """
        OmegaConf = pytest.importorskip("omegaconf").OmegaConf
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        hp = OmegaConf.create({"backbone": self._cfg(), "inference_args": {"roi_size": [16, 256, 256]}})
        got = _embedded_dynunet_config({"hyper_parameters": hp})
        assert got is not None, "a DictConfig hyper_parameters must not be skipped"
        assert got["strides"] == [1, 2, 2, 1, 2]

    @pytest.mark.unit
    def test_unresolvable_interpolation_falls_back_instead_of_raising(self):
        """Test that a config with a broken interpolation does not take down the model load.

        `to_container(resolve=True)` raises InterpolationKeyError on a missing target. The load
        should degrade (unresolved form, or None so the caller derives), never propagate.
        """
        OmegaConf = pytest.importorskip("omegaconf").OmegaConf
        from bfs2.preprocessing.label_free_selection import _embedded_dynunet_config

        cfg = self._cfg()
        cfg["dropout"] = "${nonexistent.key}"  # unresolvable
        hp = OmegaConf.create({"backbone": cfg})
        got = _embedded_dynunet_config({"hyper_parameters": hp})  # must not raise
        # Either the unresolved form came back, or None so the caller derives; both are acceptable.
        if got is not None:
            assert got["strides"] == [1, 2, 2, 1, 2]

    @pytest.mark.unit
    def test_as_plain_container_passes_through_plain_objects(self):
        """Test the normalizer is a no-op for the plain dicts real checkpoints actually store."""
        from bfs2.preprocessing.label_free_selection import _as_plain_container

        d = {"a": 1, "b": [2, 3]}
        assert _as_plain_container(d) is d
        assert _as_plain_container(None) is None


# ---------------------------------------------------------------------------
# _checkpoint_state_dict — a checkpoint's weights, or an epoch snapshot's
# ---------------------------------------------------------------------------

_SNAPSHOT = {"backbone.input_block.conv1.conv.weight": object(), "backbone.output_block.conv.conv.bias": object()}


@pytest.mark.unit
@pytest.mark.parametrize("config_path", [None, "run/config.yaml"])
def test_checkpoint_state_dict_returns_the_state_dict_entry_of_a_checkpoint(config_path):
    from bfs2.preprocessing.label_free_selection import _checkpoint_state_dict

    ckpt = {"state_dict": dict(_SNAPSHOT), "hyper_parameters": {}}

    assert _checkpoint_state_dict(ckpt, "run/run_epoch010.ckpt", config_path=config_path) is ckpt["state_dict"]


@pytest.mark.unit
def test_checkpoint_state_dict_takes_an_epoch_snapshot_as_the_weights_when_its_config_is_given():
    """The trainer saves a snapshot as the bare ``backbone.*`` weights, with no ``state_dict`` around them."""
    from bfs2.preprocessing.label_free_selection import _checkpoint_state_dict

    assert _checkpoint_state_dict(_SNAPSHOT, "run/snapshots/model_epoch010.ckpt", config_path="run/config.yaml") == (
        _SNAPSHOT
    )


@pytest.mark.unit
def test_checkpoint_state_dict_refuses_an_epoch_snapshot_without_its_config():
    from bfs2.preprocessing.label_free_selection import _checkpoint_state_dict

    with pytest.raises(ValueError, match=r"model_epoch010\.ckpt is an epoch snapshot.*config\.yaml"):
        _checkpoint_state_dict(_SNAPSHOT, "run/snapshots/model_epoch010.ckpt", config_path=None)


@pytest.mark.unit
@pytest.mark.parametrize("config_path", [None, "run/config.yaml"])
def test_checkpoint_state_dict_refuses_a_file_without_label_free_weights(config_path):
    """Read as weights, such a file would fill nothing and leave the model at its random start."""
    from bfs2.preprocessing.label_free_selection import _checkpoint_state_dict

    with pytest.raises(ValueError, match=r"other\.ckpt is not a label-free checkpoint.*'optimizer'"):
        _checkpoint_state_dict({"optimizer": {}, "epoch": 3}, "run/other.ckpt", config_path=config_path)
