"""What the review window needs to know to re-segment: paths, settings, a model.

Gathers the pieces so the window holds one object instead of six loose
arguments, and so "can this run, and if not why" is answerable before any button
is drawn. The model is loaded lazily and cached — it takes seconds, a reviewer
may never re-segment anything, and one who does will iterate settings on the
same object.

Pure Python and lazy imports: constructing one must not pull in cellpose.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfs2.segmentation.reseg_settings import ResegSettings, reseg_availability

logger = logging.getLogger(__name__)


@dataclass
class ResegContext:
    """Everything one review session needs to re-segment an object."""

    project_root: Path | None = None
    segmented_variant: str = ""
    settings: ResegSettings = field(default_factory=ResegSettings)
    model_name: str = ""
    classification_model_dir: str = ""
    # Where bundled cellpose models live, so the panel can offer the same
    # dropdown the Segment page does rather than asking for a typed name.
    cellpose_model_dir: str = ""
    anisotropy: float = 1.0
    gpu_device: int | None = 0
    # Keyed by (role, name): picking a different model for a compartment must
    # load it, not hand back the one cached under the old name.
    _models: dict[tuple[str, str], Any] = field(default_factory=dict, init=False, repr=False)

    @property
    def configured(self) -> bool:
        """Whether the paths needed to find a mask were given at all."""
        return self.project_root is not None and bool(self.segmented_variant)

    @property
    def available(self) -> bool:
        return self.configured and reseg_availability().available

    @property
    def reason(self) -> str:
        """Why re-segmentation is unavailable, naming what to supply or install."""
        if not self.configured:
            return "Pass --project_root and --segmented_variant to enable re-segmentation"
        availability = reseg_availability()
        if not availability.available:
            return availability.reason
        return ""

    def resolve(self, scene: str, storage_timepoint: int, object_id: int, role: str = "nuclei") -> Any:
        """Locate the files for one object in one compartment, or None."""
        from bfs2.segmentation.reseg_review import resolve_reseg_target

        if not self.configured:
            return None
        return resolve_reseg_target(
            self.project_root, self.segmented_variant, scene, storage_timepoint, object_id, role=role
        )

    def resolve_all(self, scene: str, storage_timepoint: int, object_id: int, roles: tuple[str, ...]) -> dict[str, Any]:
        """One target per compartment, omitting any that could not be found.

        Omitted rather than substituted: re-segmenting the nuclei mask while
        reporting it as the cell mask is the failure this is shaped to avoid.
        """
        found = {}
        for role in roles:
            target = self.resolve(scene, storage_timepoint, object_id, role=role)
            if target is None:
                logger.warning(f"No {role} mask/volume found for {scene} t{storage_timepoint}")
            else:
                found[role] = target
        return found

    def models_for(self, settings: Any) -> dict[str, Any]:
        """One loaded model per compartment the settings ask for.

        The model name comes from the settings' own role when it carries one,
        so a model chosen in the panel is the model that runs; otherwise the
        context's configured name, which is what the launcher passed.
        """
        loaded: dict[str, Any] = {}
        for role in getattr(settings, "roles", ("nuclei",)):
            name = getattr(settings.role(role), "model", "")
            try:
                loaded[role] = self.model(role=role, name=name)
            except Exception as exc:  # noqa: BLE001 - one role failing must not cost the other
                from bfs2.io.remote_file_utils import url_for_display

                # A presigned model URL carries credentials in its query string.
                logger.exception(f"Could not load the {role} model {url_for_display(name or '(default)')!r}: {exc}")
        return loaded

    def model(self, role: str = "nuclei", name: str = "") -> Any:
        """A compartment's model, loaded once and cached per compartment.

        Built with ``pretrained_model=``, never ``model_type=``: cellpose 4.0.1+
        silently ignores ``model_type`` and falls back to its own default, so a
        run would report the selected model while using another one. The
        assertion after construction is what turns that into an error.
        """
        # model_name is the *nuclei* model the launcher was given; falling back
        # to it for the cell role would load the nuclei weights and report them
        # as the cell model -- the same wrong-compartment failure the
        # channel-aware path resolution exists to prevent.
        fallback = self.model_name if role == "nuclei" else ""
        name = name or fallback or "cpsam"
        cached = self._models.get((role, name))
        if cached is not None:
            return cached
        from cellpose import models

        from bfs2.segmentation.model_urls import fetch_model_url, is_model_url
        from bfs2.segmentation.orchestrator import _assert_loaded_model_matches

        # A weights URL loads from its verified local copy, downloaded on first use.
        weights = str(fetch_model_url(name)) if is_model_url(name) else name
        logger.info(f"Loading the {role} model {weights!r} for re-segmentation")
        # Derived from gpu_device: passing None means "no GPU", and hardcoding
        # gpu=True there would demand one the caller said it did not have.
        model = models.CellposeModel(pretrained_model=weights, gpu=self.gpu_device is not None)
        # Cellpose substitutes its default for any name it does not recognise --
        # a warning, not a raise -- so without this a typo mislabels the run.
        _assert_loaded_model_matches(role, weights, model)
        self._models[(role, name)] = model
        return model
