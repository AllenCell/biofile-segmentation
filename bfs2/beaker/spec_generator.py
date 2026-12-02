"""Generate Beaker experiment YAML specs for BFS2 batch processing.

Translates BFS2 batch processing configuration into Beaker ExperimentSpec
YAML files that can be submitted via ``beaker experiment create``.

The generated spec runs the same ``bfs batch`` command used locally,
inside a Docker container with GPU access.  Multi-node parallelism is
achieved via Beaker replicas + automatic dataset sharding (each replica
processes a disjoint subset of files using BEAKER_REPLICA_RANK).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BeakerJobConfig:
    """Configuration for a BFS2 Beaker experiment.

    Attributes:
        docker_image: Docker image with BFS2 installed (GHCR tag).
        beaker_image: Beaker-hosted image reference (e.g. "username/bfs2-gpu-full-v2"
            or a Beaker image ID from ``beaker image create``). When set, the spec
            references this Beaker image instead of pulling ``docker_image`` from a
            registry — use this for private images the cluster can't pull from an
            external registry. Takes precedence over ``docker_image`` when non-empty.
        workspace: Beaker workspace name (e.g. "ai2/bfs2").
        cluster: Beaker cluster to run on (e.g. "ai2/jupiter-cirrascale-2").
        budget: Beaker budget account.
        priority: Task priority (normal, high, urgent, low, preemptible).
        preemptible: Whether the job can be preempted.
        gpu_count: Number of GPUs per replica/node.
        gpu_type: GPU type constraint (e.g. "h100", "a100").
        memory: Memory per replica (e.g. "64GiB").
        shared_memory: Shared memory /dev/shm (e.g. "16GiB").
        cpu_count: CPUs per replica.
        num_replicas: Number of parallel nodes (>1 enables dataset sharding).
        params_csv_source: Beaker dataset ID or local path for params CSV.
        dataset_csv_source: Beaker dataset ID or local path for dataset CSV.
        input_data_source: Beaker dataset ID, Weka bucket, or host path for raw data.
        input_data_mount: Mount point for input data inside container.
        models_source: Beaker dataset ID, Weka bucket, or host path for the
            bundled Cellpose/labelfree/classification models (>2GB). Empty
            means the container relies on models baked into the image.
        models_mount: Mount point for models inside container; also exported
            as the ``BFS2_MODELS_DIR`` env var so runtime code picks it up.
        stages: Pipeline stages to run.
        output_dir: Output directory inside container (default: /results for Beaker).
        extra_batch_args: Additional arguments passed to ``bfs batch``.
        env_vars: Extra environment variables (literal name -> value).
        env_secrets: Secret-backed environment variables (env var name ->
            Beaker secret name). Used to inject credentials such as
            ``AWS_ACCESS_KEY_ID``/``AWS_SECRET_ACCESS_KEY`` for s3:// dataset
            access without writing them into the spec. The named secrets must
            exist in the workspace (``beaker secret write <name> <value>``).
        description: Human-readable experiment description.
        timeout_hours: Maximum runtime per replica in hours (0 = no limit).
        max_retries: Number of automatic retries on preemption/failure (0-10).
        propagate_preemption: Whether preemption of one replica cancels all.
    """

    # Image
    docker_image: str = "ghcr.io/allencell/bfs2-gpu:latest"
    # Beaker-hosted image ref; takes precedence over docker_image when set.
    beaker_image: str = ""

    # Beaker settings
    workspace: str = ""
    cluster: str = ""
    budget: str | None = None
    priority: str = "normal"
    preemptible: bool = False

    # Resources per replica
    gpu_count: int = 1
    gpu_type: str = ""
    memory: str = "64GiB"
    shared_memory: str = "16GiB"
    cpu_count: float = 16.0

    # Multi-node sharding
    num_replicas: int = 1

    # Data sources (Beaker dataset IDs, Weka buckets, or host paths)
    params_csv_source: str = ""
    dataset_csv_source: str = ""
    input_data_source: str = ""
    input_data_mount: str = "/input"
    # Optional models bundle (Cellpose/labelfree/classification). Beaker dataset
    # ID, Weka bucket, or host path — same semantics as input_data_source.
    # When empty, the container relies on models baked into the Docker image.
    models_source: str = ""
    models_mount: str = "/app/models"

    # BFS2 pipeline config
    stages: str = "preprocess,segment,features,track"
    output_dir: str = "/results"
    extra_batch_args: list[str] = field(default_factory=list)

    # Command override. When ``command_args`` is non-empty it *replaces* the
    # auto-built ``["batch", ...]`` argument list entirely — used to run a
    # different subcommand in-container (e.g. ``train_labelfree_select``). The
    # batch-specific ``/config`` param/dataset mounts and argument rewriting are
    # skipped in that case; provide any needed mounts via ``extra_data_mounts``.
    task_name: str = "bfs2-batch"
    command_args: list[str] = field(default_factory=list)
    # Arbitrary extra data mounts, keyed by **container mount_path -> source**
    # (mount paths are unique, so two mounts can share one source without
    # colliding). Sources follow the same hostPath/weka/beaker heuristics as the
    # other *_source fields. Use for training project dirs and the model zoo.
    extra_data_mounts: dict[str, str] = field(default_factory=dict)

    # Environment
    env_vars: dict[str, str] = field(default_factory=dict)
    env_secrets: dict[str, str] = field(default_factory=dict)

    # Metadata
    description: str = ""
    timeout_hours: float = 0

    # Preemption / retry
    max_retries: int = 0
    propagate_preemption: bool = True


def _make_data_source(source: str) -> dict[str, str]:
    """Convert a source string to a Beaker DataSource dict.

    Heuristics:
    - Starts with "/" -> hostPath
    - Contains "/" but no ":" -> beaker dataset
    - Starts with "weka://" -> weka bucket
    - Otherwise -> beaker dataset
    """
    if source.startswith("weka://"):
        return {"weka": source.removeprefix("weka://")}
    if source.startswith("/"):
        # DataMount.source is sent to Beaker as a raw dict, so it needs the
        # server's camelCase key; ``host_path`` fails with
        # ``json: unknown field "host_path"`` at submit time.
        return {"hostPath": source}
    return {"beaker": source}


def _make_data_mount(source: str, mount_path: str) -> dict[str, Any]:
    """Create a DataMount dict."""
    return {
        "source": _make_data_source(source),
        "mount_path": mount_path,
    }


def generate_beaker_spec(config: BeakerJobConfig) -> dict[str, Any]:
    """Generate a Beaker ExperimentSpec dict from BFS2 config.

    Returns a dict matching Beaker's v2 experiment spec schema, ready
    to be serialized to YAML and submitted via ``beaker experiment create``.
    """
    # Datasets to mount
    datasets: list[dict[str, Any]] = []

    if config.command_args:
        # Explicit command override (e.g. train_labelfree_select). Use it
        # verbatim and skip the batch-specific /config param/dataset mounts.
        arguments: list[str] = list(config.command_args)
    else:
        # Build the default ``bfs batch`` command. ``stages`` may arrive as a
        # tuple/list (Fire parses ``--stages preprocess,segment`` into a tuple)
        # — normalize to the comma-separated string ``bfs batch`` expects.
        if isinstance(config.stages, (list, tuple)):
            stages_arg = ",".join(str(s).strip() for s in config.stages)
        else:
            stages_arg = str(config.stages)

        arguments = [
            "batch",
            "/config/params.csv",
            "/config/dataset.csv",
            "--stages",
            stages_arg,
            "--output-dir",
            config.output_dir,
            "--gpu",
        ]
        arguments.extend(config.extra_batch_args)

        if config.params_csv_source and config.dataset_csv_source:
            # If both are from the same source, mount once
            if config.params_csv_source == config.dataset_csv_source:
                datasets.append(_make_data_mount(config.params_csv_source, "/config"))
            else:
                datasets.append(_make_data_mount(config.params_csv_source, "/config/params"))
                datasets.append(_make_data_mount(config.dataset_csv_source, "/config/dataset"))
                # Adjust arguments for split mounts
                arguments[1] = "/config/params/processing_parameters.csv"
                arguments[2] = "/config/dataset/dataset.csv"
        elif config.params_csv_source:
            datasets.append(_make_data_mount(config.params_csv_source, "/config"))

    if config.input_data_source:
        datasets.append(_make_data_mount(config.input_data_source, config.input_data_mount))

    if config.models_source:
        datasets.append(_make_data_mount(config.models_source, config.models_mount))

    # Arbitrary extra mounts (training project dirs, model zoo, ...), keyed by
    # container mount_path -> source.
    for mount_path, source in config.extra_data_mounts.items():
        if not source or not mount_path:
            raise ValueError(
                "Invalid extra_data_mounts entry: both mount_path and source must be "
                f"non-empty (got mount_path={mount_path!r}, source={source!r})."
            )
        datasets.append(_make_data_mount(source, mount_path))

    # Fail fast on duplicate container mount paths — two dataset entries pointing
    # at the same mount_path (e.g. an extra_data_mounts key colliding with
    # models_mount or /config) are silently accepted by us but fail opaquely at
    # Beaker submission time.
    mount_paths = [d["mount_path"] for d in datasets]
    dupes = sorted({p for p in mount_paths if mount_paths.count(p) > 1})
    if dupes:
        raise ValueError(f"Duplicate dataset mount_path(s): {', '.join(dupes)}.")

    # Environment variables. NVIDIA_VISIBLE_DEVICES must not be set here: Beaker
    # assigns GPUs from ``gpu_count`` and refuses the container with "forbidden
    # environment variable".
    env_vars: list[dict[str, str]] = [
        {"name": "BFS_LOG_LEVEL", "value": "INFO"},
    ]
    if config.models_source:
        env_vars.append({"name": "BFS2_MODELS_DIR", "value": config.models_mount})

    # A name in both maps would emit two entries for the same var — ambiguous
    # at runtime and it would leak the literal value of a secret-backed var.
    overlap = set(config.env_vars) & set(config.env_secrets)
    if overlap:
        raise ValueError(
            f"Env var name(s) in both env_vars and env_secrets: {', '.join(sorted(overlap))}. "
            "Keep sensitive values in env_secrets only."
        )

    for name, value in config.env_vars.items():
        env_vars.append({"name": name, "value": value})
    # Secret-backed env vars (e.g. AWS creds for s3:// datasets). Beaker
    # resolves each from a named workspace secret at runtime.
    for name, secret_name in config.env_secrets.items():
        if not name or not secret_name:
            raise ValueError(
                "Invalid env_secrets entry: both the env var name and the Beaker "
                f"secret name must be non-empty (got name={name!r}, secret={secret_name!r})."
            )
        env_vars.append({"name": name, "secret": secret_name})

    # Task resources
    resources: dict[str, Any] = {}
    if config.gpu_count > 0:
        resources["gpu_count"] = config.gpu_count
    if config.memory:
        resources["memory"] = config.memory
    if config.shared_memory:
        resources["shared_memory"] = config.shared_memory
    if config.cpu_count:
        resources["cpu_count"] = config.cpu_count

    # Context (cluster + priority)
    context: dict[str, Any] = {}
    if config.priority:
        context["priority"] = config.priority
    if config.preemptible:
        context["preemptible"] = True

    # Constraints for GPU type
    constraints: dict[str, Any] = {}
    if config.cluster:
        constraints["cluster"] = [config.cluster]
    if config.gpu_type:
        # GPU type filtering via Beaker constraints
        env_vars.append({"name": "BFS_GPU_TYPE", "value": config.gpu_type})

    # Image: a Beaker-hosted image (no registry pull) when given, else a
    # docker registry reference.
    image_ref = {"beaker": config.beaker_image} if config.beaker_image else {"docker": config.docker_image}

    # Task spec
    task: dict[str, Any] = {
        "name": config.task_name,
        "image": image_ref,
        "command": ["bfs"],
        "arguments": arguments,
        "result": {"path": config.output_dir},
        "context": context,
        "resources": resources,
        "env_vars": env_vars,
        "datasets": datasets if datasets else None,
    }

    if constraints:
        task["constraints"] = constraints

    if config.num_replicas > 1:
        task["replicas"] = config.num_replicas
        task["leader_selection"] = False
        task["propagate_failure"] = True
        task["propagate_preemption"] = config.propagate_preemption

    if config.timeout_hours > 0:
        task["timeout"] = int(config.timeout_hours * 3600 * 1_000_000_000)  # nanoseconds

    # Remove None values
    task = {k: v for k, v in task.items() if v is not None}

    # Experiment spec
    spec: dict[str, Any] = {
        "version": "v2",
        "tasks": [task],
    }

    if config.budget:
        spec["budget"] = config.budget
    if config.description:
        spec["description"] = config.description
    if config.max_retries > 0:
        spec["retry"] = {"allowed_task_retries": min(config.max_retries, 10)}

    return spec


def generate_beaker_yaml(config: BeakerJobConfig, output_path: Path) -> Path:
    """Generate and write a Beaker experiment YAML spec file.

    Args:
        config: BFS2 Beaker job configuration.
        output_path: Path to write the YAML file.

    Returns:
        Path to the written YAML file.
    """
    spec = generate_beaker_spec(config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="\n") as f:
        # safe_dump never emits Python-specific tags (e.g. !!python/tuple)
        # that Beaker's Go YAML parser cannot read.
        yaml.safe_dump(spec, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    return output_path
