"""Tests for Beaker spec generation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bfs2.beaker.spec_generator import BeakerJobConfig, generate_beaker_spec, generate_beaker_yaml


@pytest.mark.unit
class TestBeakerJobConfig:
    """Test BeakerJobConfig defaults and field types."""

    def test_default_config(self):
        config = BeakerJobConfig()
        assert config.gpu_count == 1
        assert config.num_replicas == 1
        assert config.output_dir == "/results"
        assert config.stages == "preprocess,segment,features,track"
        assert config.priority == "normal"

    def test_custom_config(self):
        config = BeakerJobConfig(
            docker_image="custom:v1",
            cluster="ai2/jupiter",
            gpu_count=8,
            gpu_type="h100",
            num_replicas=4,
            budget="ai2/bfs2",
        )
        assert config.docker_image == "custom:v1"
        assert config.cluster == "ai2/jupiter"
        assert config.gpu_count == 8
        assert config.num_replicas == 4
        assert config.budget == "ai2/bfs2"


@pytest.mark.unit
class TestGenerateBeakerSpec:
    """Test Beaker experiment spec generation."""

    def test_minimal_spec(self):
        config = BeakerJobConfig()
        spec = generate_beaker_spec(config)

        assert spec["version"] == "v2"
        assert len(spec["tasks"]) == 1
        task = spec["tasks"][0]
        assert task["name"] == "bfs2-batch"
        assert task["image"]["docker"] == config.docker_image
        assert task["command"] == ["bfs"]
        assert "batch" in task["arguments"]
        assert task["result"]["path"] == "/results"

    def test_beaker_image_uses_beaker_ref(self):
        """A Beaker-hosted image emits {'beaker': ref} and no docker pull."""
        config = BeakerJobConfig(beaker_image="user/bfs2-gpu-full-v2")
        spec = generate_beaker_spec(config)
        image = spec["tasks"][0]["image"]

        assert image == {"beaker": "user/bfs2-gpu-full-v2"}
        assert "docker" not in image

    def test_beaker_image_takes_precedence_over_docker(self):
        """When both are set, the Beaker image wins (no registry pull)."""
        config = BeakerJobConfig(
            docker_image="ghcr.io/x/bfs2:latest",
            beaker_image="user/bfs2-gpu-full-v2",
        )
        spec = generate_beaker_spec(config)
        assert spec["tasks"][0]["image"] == {"beaker": "user/bfs2-gpu-full-v2"}

    def test_gpu_resources(self):
        config = BeakerJobConfig(gpu_count=8, memory="128GiB", cpu_count=64)
        spec = generate_beaker_spec(config)
        resources = spec["tasks"][0]["resources"]

        assert resources["gpu_count"] == 8
        assert resources["memory"] == "128GiB"
        assert resources["cpu_count"] == 64

    def test_multi_replica(self):
        config = BeakerJobConfig(num_replicas=4)
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]

        assert task["replicas"] == 4
        assert task["leader_selection"] is False
        assert task["propagate_failure"] is True

    def test_single_replica_no_replica_fields(self):
        config = BeakerJobConfig(num_replicas=1)
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]

        assert "replicas" not in task
        assert "leader_selection" not in task

    def test_beaker_dataset_mount(self):
        config = BeakerJobConfig(
            params_csv_source="user/my-params",
            dataset_csv_source="user/my-dataset",
            input_data_source="user/raw-data",
        )
        spec = generate_beaker_spec(config)
        datasets = spec["tasks"][0]["datasets"]

        assert len(datasets) == 3
        assert datasets[0]["source"]["beaker"] == "user/my-params"
        assert datasets[2]["source"]["beaker"] == "user/raw-data"
        assert datasets[2]["mount_path"] == "/input"

    def test_weka_data_source(self):
        config = BeakerJobConfig(input_data_source="weka://my-bucket")
        spec = generate_beaker_spec(config)
        datasets = spec["tasks"][0]["datasets"]

        weka_mount = [d for d in datasets if "weka" in d["source"]]
        assert len(weka_mount) == 1
        assert weka_mount[0]["source"]["weka"] == "my-bucket"

    def test_host_path_data_source(self):
        config = BeakerJobConfig(input_data_source="/mnt/data/images")
        spec = generate_beaker_spec(config)
        datasets = spec["tasks"][0]["datasets"]

        host_mount = [d for d in datasets if "hostPath" in d["source"]]
        assert len(host_mount) == 1
        assert host_mount[0]["source"]["hostPath"] == "/mnt/data/images"

    def test_same_config_dataset_merged(self):
        """When params and dataset CSV are from the same source, mount once."""
        config = BeakerJobConfig(
            params_csv_source="user/config-data",
            dataset_csv_source="user/config-data",
        )
        spec = generate_beaker_spec(config)
        datasets = spec["tasks"][0]["datasets"]

        assert len(datasets) == 1
        assert datasets[0]["mount_path"] == "/config"

    def test_stages_in_arguments(self):
        config = BeakerJobConfig(stages="preprocess,segment")
        spec = generate_beaker_spec(config)
        args = spec["tasks"][0]["arguments"]

        stages_idx = args.index("--stages")
        assert args[stages_idx + 1] == "preprocess,segment"

    def test_stages_tuple_coerced_to_comma_string(self):
        """Fire parses --stages preprocess,segment into a tuple; it must
        serialize as the comma-separated string bfs batch expects."""
        config = BeakerJobConfig(stages=("preprocess", "segment"))
        spec = generate_beaker_spec(config)
        args = spec["tasks"][0]["arguments"]

        stages_idx = args.index("--stages")
        assert args[stages_idx + 1] == "preprocess,segment"

    def test_stages_list_coerced_to_comma_string(self):
        config = BeakerJobConfig(stages=["preprocess", "segment", "track"])
        spec = generate_beaker_spec(config)
        args = spec["tasks"][0]["arguments"]

        stages_idx = args.index("--stages")
        assert args[stages_idx + 1] == "preprocess,segment,track"

    def test_never_sets_nvidia_visible_devices(self):
        """Beaker rejects the container when the spec sets NVIDIA_VISIBLE_DEVICES."""
        names = {e["name"] for e in generate_beaker_spec(BeakerJobConfig())["tasks"][0]["env_vars"]}
        assert "NVIDIA_VISIBLE_DEVICES" not in names

    def test_env_vars(self):
        config = BeakerJobConfig(env_vars={"MY_VAR": "my_value"})
        spec = generate_beaker_spec(config)
        env_vars = spec["tasks"][0]["env_vars"]

        custom = [ev for ev in env_vars if ev["name"] == "MY_VAR"]
        assert len(custom) == 1
        assert custom[0]["value"] == "my_value"

    def test_env_secrets_emit_secret_backed_env_vars(self):
        """Secret-backed env vars (e.g. S3 creds) reference a Beaker secret
        by name rather than embedding a literal value."""
        config = BeakerJobConfig(
            env_secrets={
                "AWS_ACCESS_KEY_ID": "aws-key",
                "AWS_SECRET_ACCESS_KEY": "aws-secret",
            }
        )
        spec = generate_beaker_spec(config)
        env_map = {e["name"]: e for e in spec["tasks"][0]["env_vars"]}

        assert env_map["AWS_ACCESS_KEY_ID"] == {
            "name": "AWS_ACCESS_KEY_ID",
            "secret": "aws-key",
        }
        assert env_map["AWS_SECRET_ACCESS_KEY"] == {
            "name": "AWS_SECRET_ACCESS_KEY",
            "secret": "aws-secret",
        }
        # No literal "value" key leaks the credential into the spec.
        assert "value" not in env_map["AWS_ACCESS_KEY_ID"]

    def test_env_var_in_both_maps_raises(self):
        """A name in both env_vars and env_secrets is rejected (would emit a
        duplicate entry and leak the literal value)."""
        config = BeakerJobConfig(
            env_vars={"AWS_ACCESS_KEY_ID": "literal-leak"},
            env_secrets={"AWS_ACCESS_KEY_ID": "aws-key"},
        )
        with pytest.raises(ValueError, match="both env_vars and env_secrets"):
            generate_beaker_spec(config)

    def test_empty_env_secret_binding_raises(self):
        """An empty secret name (or env var name) is rejected."""
        config = BeakerJobConfig(env_secrets={"AWS_ACCESS_KEY_ID": ""})
        with pytest.raises(ValueError, match="must be non-empty"):
            generate_beaker_spec(config)

    def test_budget_in_spec(self):
        config = BeakerJobConfig(budget="ai2/bfs2")
        spec = generate_beaker_spec(config)
        assert spec["budget"] == "ai2/bfs2"

    def test_no_budget_when_empty(self):
        config = BeakerJobConfig()
        spec = generate_beaker_spec(config)
        assert "budget" not in spec

    def test_cluster_in_constraints(self):
        config = BeakerJobConfig(cluster="ai2/jupiter")
        spec = generate_beaker_spec(config)
        constraints = spec["tasks"][0]["constraints"]
        assert "ai2/jupiter" in constraints["cluster"]

    def test_timeout(self):
        config = BeakerJobConfig(timeout_hours=24)
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        assert task["timeout"] == 24 * 3600 * 1_000_000_000

    def test_description(self):
        config = BeakerJobConfig(description="Test experiment")
        spec = generate_beaker_spec(config)
        assert spec["description"] == "Test experiment"

    def test_generate_beaker_spec_no_modelsource_omits_mount_and_env(self):
        """Ensure no models mount or env vars when no models_source provided."""
        config = BeakerJobConfig(params_csv_source="01ABC")
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        env_names = {e["name"] for e in task["env_vars"]}
        assert "BFS2_MODELS_DIR" not in env_names
        mounts = task.get("datasets") or []
        assert not any(m.get("mount_path") == "/app/models" for m in mounts)

    def test_generate_beaker_spec_beaker_modelsource_mounts_and_sets_env(self):
        """Beaker dataset ID as models_source creates mount and sets BFS2_MODELS_DIR."""
        config = BeakerJobConfig(params_csv_source="01ABC", models_source="01MODELS")
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        models_mounts = [m for m in task["datasets"] if m["mount_path"] == "/app/models"]
        assert len(models_mounts) == 1
        assert models_mounts[0]["source"] == {"beaker": "01MODELS"}
        env_map = {e["name"]: e["value"] for e in task["env_vars"]}
        assert env_map["BFS2_MODELS_DIR"] == "/app/models"

    def test_generate_beaker_spec_weka_modelsource_sets_weka_source(self):
        """Weka URI as models_source sets weka mount source."""
        config = BeakerJobConfig(models_source="weka://ai2/bfs2-models")
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        models_mount = [m for m in task["datasets"] if m["mount_path"] == "/app/models"][0]
        assert models_mount["source"] == {"weka": "ai2/bfs2-models"}

    def test_generate_beaker_spec_hostpath_modelsource_custom_mount_and_env(self):
        """Host path with custom mount point sets host_path source and custom BFS2_MODELS_DIR."""
        config = BeakerJobConfig(
            models_source="/mnt/nfs/bfs2_models",
            models_mount="/opt/models",
        )
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        models_mount = [m for m in task["datasets"] if m["mount_path"] == "/opt/models"][0]
        assert models_mount["source"] == {"hostPath": "/mnt/nfs/bfs2_models"}
        env_map = {e["name"]: e["value"] for e in task["env_vars"]}
        assert env_map["BFS2_MODELS_DIR"] == "/opt/models"


@pytest.mark.unit
class TestCommandOverride:
    """Test the command_args / task_name / extra_data_mounts generalization
    that lets a spec run a training subcommand instead of ``bfs batch``."""

    def test_command_args_replace_batch_arguments(self):
        config = BeakerJobConfig(
            task_name="bfs2-labelfree-train",
            command_args=[
                "train_labelfree_select",
                "--project-dirs",
                "/projects/3500008771",
                "--ckpts",
                "/zoo/case1/nuclei/epoch_590.ckpt",
                "--compartment",
                "nuclei",
                "--output-dir",
                "/results",
            ],
        )
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]

        assert task["name"] == "bfs2-labelfree-train"
        assert task["command"] == ["bfs"]
        assert task["arguments"][0] == "train_labelfree_select"
        # No batch leftovers.
        assert "batch" not in task["arguments"]

    def test_command_args_skip_config_mounts(self):
        """With a command override, the batch-specific /config param/dataset
        mounts and argument rewriting are skipped."""
        config = BeakerJobConfig(
            command_args=["train_labelfree_select", "--output-dir", "/results"],
            params_csv_source="user/should-not-mount",
            dataset_csv_source="user/should-not-mount-either",
        )
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        mounts = task.get("datasets") or []
        assert not any(m.get("mount_path", "").startswith("/config") for m in mounts)

    def test_extra_data_mounts_appended(self):
        # keyed by container mount_path -> source
        config = BeakerJobConfig(
            command_args=["train_labelfree_select"],
            extra_data_mounts={"/projects": "ai2/projects", "/zoo": "ai2/zoo"},
        )
        spec = generate_beaker_spec(config)
        datasets = spec["tasks"][0]["datasets"]
        by_mount = {d["mount_path"]: d["source"] for d in datasets}
        assert by_mount["/projects"] == {"beaker": "ai2/projects"}
        assert by_mount["/zoo"] == {"beaker": "ai2/zoo"}

    def test_extra_data_mounts_host_and_weka(self):
        config = BeakerJobConfig(
            command_args=["train_labelfree_select"],
            extra_data_mounts={"/projects": "/data/projects", "/zoo": "weka://ns/zoo"},
        )
        spec = generate_beaker_spec(config)
        by_mount = {d["mount_path"]: d["source"] for d in spec["tasks"][0]["datasets"]}
        assert by_mount["/projects"] == {"hostPath": "/data/projects"}
        assert by_mount["/zoo"] == {"weka": "ns/zoo"}

    def test_extra_data_mounts_same_source_two_mounts(self):
        """One source mounted at two paths must not collapse (mount_path key)."""
        config = BeakerJobConfig(
            command_args=["train_labelfree_select"],
            extra_data_mounts={"/projects": "ai2/shared", "/zoo": "ai2/shared"},
        )
        spec = generate_beaker_spec(config)
        mounts = {d["mount_path"] for d in spec["tasks"][0]["datasets"]}
        assert mounts == {"/projects", "/zoo"}

    def test_empty_extra_data_mount_raises(self):
        config = BeakerJobConfig(
            command_args=["train_labelfree_select"],
            extra_data_mounts={"/projects": ""},
        )
        with pytest.raises(ValueError, match="non-empty"):
            generate_beaker_spec(config)

    def test_duplicate_mount_path_raises(self):
        """An extra mount colliding with models_mount must fail fast, not silently."""
        config = BeakerJobConfig(
            command_args=["train_labelfree_select"],
            models_source="ai2/models",
            models_mount="/app/models",
            extra_data_mounts={"/app/models": "ai2/other"},
        )
        with pytest.raises(ValueError, match="Duplicate dataset mount_path"):
            generate_beaker_spec(config)

    def test_default_task_name_still_batch(self):
        """No override → unchanged batch behavior and task name."""
        config = BeakerJobConfig()
        spec = generate_beaker_spec(config)
        task = spec["tasks"][0]
        assert task["name"] == "bfs2-batch"
        assert "batch" in task["arguments"]

    def test_command_override_yaml_has_no_python_tags(self, tmp_path: Path):
        config = BeakerJobConfig(
            task_name="lf-train",
            command_args=["train_labelfree_select", "--compartment", "nuclei"],
            extra_data_mounts={"/projects": "ai2/projects"},
        )
        output = tmp_path / "spec.yaml"
        generate_beaker_yaml(config, output)
        text = output.read_text()
        assert "!!python" not in text
        loaded = yaml.safe_load(text)
        assert loaded["tasks"][0]["arguments"][0] == "train_labelfree_select"


@pytest.mark.unit
class TestBeakerTrainSpecCLI:
    """`bfs beaker train_spec` emits a spec that runs a training command."""

    def test_train_spec_writes_training_yaml(self, tmp_path: Path):
        from bfs2.cli import BeakerCommands

        out = tmp_path / "train-spec.yaml"
        BeakerCommands().train_spec(
            "train_labelfree_select --project-dirs /projects/3500008771 "
            "--ckpts /zoo/case1/nuclei/epoch_590.ckpt --compartment nuclei --output-dir /results",
            projects_source="ai2/projects",
            zoo_source="ai2/zoo",
            cluster="ai2/jupiter",
            budget="ai2/bfs2",
            gpu_count=2,
            output=str(out),
        )
        loaded = yaml.safe_load(out.read_text())
        task = loaded["tasks"][0]

        assert task["name"] == "bfs2-labelfree-train"
        assert task["command"] == ["bfs"]
        assert task["arguments"][0] == "train_labelfree_select"
        by_mount = {d["mount_path"]: d["source"] for d in task["datasets"]}
        assert by_mount["/projects"] == {"beaker": "ai2/projects"}
        assert by_mount["/zoo"] == {"beaker": "ai2/zoo"}
        assert task["resources"]["gpu_count"] == 2
        assert loaded["budget"] == "ai2/bfs2"

    def test_train_spec_empty_command_raises(self, tmp_path: Path):
        from bfs2.cli import BeakerCommands

        with pytest.raises(ValueError, match="empty"):
            BeakerCommands().train_spec(
                "   ",
                projects_source="ai2/p",
                zoo_source="ai2/z",
                output=str(tmp_path / "x.yaml"),
            )

    def test_train_spec_identical_mounts_raise(self, tmp_path: Path):
        from bfs2.cli import BeakerCommands

        with pytest.raises(ValueError, match="must differ"):
            BeakerCommands().train_spec(
                "train_labelfree_select --compartment nuclei",
                projects_source="ai2/p",
                zoo_source="ai2/z",
                projects_mount="/shared",
                zoo_mount="/shared",
                output=str(tmp_path / "x.yaml"),
            )

    def test_train_spec_result_path_follows_command_output_dir(self, tmp_path: Path):
        """Beaker's result.path must track the command's own --output-dir."""
        from bfs2.cli import BeakerCommands

        out = tmp_path / "spec.yaml"
        BeakerCommands().train_spec(
            "train_labelfree_select --compartment nuclei --output-dir /custom/out",
            projects_source="ai2/p",
            zoo_source="ai2/z",
            output_dir="/results",  # divergent param — command wins
            output=str(out),
        )
        task = yaml.safe_load(out.read_text())["tasks"][0]
        assert task["result"]["path"] == "/custom/out"


@pytest.mark.unit
class TestGenerateBeakerYaml:
    """Test YAML file output."""

    def test_write_yaml(self, tmp_path: Path):
        config = BeakerJobConfig(
            docker_image="bfs2-gpu:test",
            gpu_count=4,
            num_replicas=2,
            budget="ai2/bfs2",
        )
        output = tmp_path / "spec.yaml"
        result = generate_beaker_yaml(config, output)

        assert result == output
        assert output.exists()

        with open(output) as f:
            loaded = yaml.safe_load(f)

        assert loaded["version"] == "v2"
        assert loaded["budget"] == "ai2/bfs2"
        assert loaded["tasks"][0]["replicas"] == 2

    def test_creates_parent_dirs(self, tmp_path: Path):
        output = tmp_path / "nested" / "dir" / "spec.yaml"
        config = BeakerJobConfig()
        generate_beaker_yaml(config, output)
        assert output.exists()

    def test_tuple_stages_yaml_has_no_python_tags(self, tmp_path: Path):
        """A tuple stages value must not emit !!python/tuple — Beaker's Go
        YAML parser cannot read Python-specific tags."""
        config = BeakerJobConfig(stages=("preprocess", "segment"))
        output = tmp_path / "spec.yaml"
        generate_beaker_yaml(config, output)

        text = output.read_text()
        assert "!!python/tuple" not in text
        # Round-trips through the strict safe loader (mimics a Go YAML parser).
        loaded = yaml.safe_load(text)
        args = loaded["tasks"][0]["arguments"]
        assert args[args.index("--stages") + 1] == "preprocess,segment"
