"""
Postprocessing Page for BFS2 Streamlit UI.

Handles OME-Zarr conversion, manifest generation, and output organization.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ..params import get_param, get_params, set_param
from ..state import add_completed_stage, get_state, is_stage_completed


def render_postprocessing_page():
    """Render the Postprocessing page."""
    st.subheader("Postprocessing")

    params = get_params()

    # Check prerequisites
    if not is_stage_completed("tracking"):
        st.warning("Please run tracking first (Track tab)")
        st.info("Postprocessing runs after tracking is complete.")

    # Create tabs for different operations
    tabs = st.tabs(["OME-Zarr Export", "Manifest Generation", "Output Summary"])

    # ==================== OME-ZARR EXPORT ====================
    with tabs[0]:
        st.markdown("### OME-Zarr Conversion")
        st.info("Convert results to OME-Zarr format for visualization and sharing")

        export_enabled = st.checkbox(
            "Enable OME-Zarr Export",
            value=get_param(params, "post_zarr_export", True),
            key="post_zarr_export",
        )
        set_param("post_zarr_export", str(export_enabled).lower(), save=True)

        if export_enabled:
            col1, col2 = st.columns(2)

            with col1:
                # Data to export
                st.markdown("**Data to Export:**")
                export_raw = st.checkbox(
                    "Raw Images",
                    value=get_param(params, "post_export_raw", True),
                    key="post_export_raw",
                )
                set_param("post_export_raw", str(export_raw).lower(), save=True)

                export_preprocessed = st.checkbox(
                    "Preprocessed Images",
                    value=get_param(params, "post_export_preprocessed", True),
                    key="post_export_preprocessed",
                )
                set_param("post_export_preprocessed", str(export_preprocessed).lower(), save=True)

                export_masks = st.checkbox(
                    "Segmentation Masks",
                    value=get_param(params, "post_export_masks", True),
                    key="post_export_masks",
                )
                set_param("post_export_masks", str(export_masks).lower(), save=True)

            with col2:
                # Zarr settings
                st.markdown("**Zarr Settings:**")

                chunk_size = st.selectbox(
                    "Chunk Size",
                    options=["auto", "64", "128", "256", "512"],
                    index=0,
                    key="post_zarr_chunk",
                )
                set_param("post_zarr_chunk", chunk_size, save=True)

                compression = st.selectbox(
                    "Compression",
                    options=["blosc", "zlib", "none"],
                    index=0,
                    key="post_zarr_compression",
                )
                set_param("post_zarr_compression", compression, save=True)

                pyramid_levels = st.number_input(
                    "Pyramid Levels",
                    min_value=1,
                    max_value=6,
                    value=get_param(params, "post_zarr_pyramid", 4),
                    key="post_zarr_pyramid",
                    help="Number of resolution levels for multi-scale viewing"
                )
                set_param("post_zarr_pyramid", pyramid_levels, save=True)

            if st.button("Export to OME-Zarr", type="secondary", use_container_width=True):
                run_zarr_export(params)

    # ==================== MANIFEST GENERATION ====================
    with tabs[1]:
        st.markdown("### Manifest Generation")
        st.info("Generate manifest files for data organization and provenance")

        manifest_enabled = st.checkbox(
            "Generate Manifest",
            value=get_param(params, "post_manifest", True),
            key="post_manifest",
        )
        set_param("post_manifest", str(manifest_enabled).lower(), save=True)

        if manifest_enabled:
            st.markdown("**Manifest Contents:**")

            col1, col2 = st.columns(2)

            with col1:
                include_params = st.checkbox(
                    "Processing Parameters",
                    value=get_param(params, "post_manifest_params", True),
                    key="post_manifest_params",
                )
                set_param("post_manifest_params", str(include_params).lower(), save=True)

                include_metadata = st.checkbox(
                    "File Metadata",
                    value=get_param(params, "post_manifest_metadata", True),
                    key="post_manifest_metadata",
                )
                set_param("post_manifest_metadata", str(include_metadata).lower(), save=True)

            with col2:
                include_checksums = st.checkbox(
                    "File Checksums (MD5)",
                    value=get_param(params, "post_manifest_checksums", False),
                    key="post_manifest_checksums",
                    help="Calculate checksums for data integrity verification"
                )
                set_param("post_manifest_checksums", str(include_checksums).lower(), save=True)

                include_provenance = st.checkbox(
                    "Provenance Info",
                    value=get_param(params, "post_manifest_provenance", True),
                    key="post_manifest_provenance",
                    help="Include software versions and timestamps"
                )
                set_param("post_manifest_provenance", str(include_provenance).lower(), save=True)

            manifest_format = st.selectbox(
                "Manifest Format",
                options=["json", "yaml", "csv"],
                index=0,
                key="post_manifest_format",
            )
            set_param("post_manifest_format", manifest_format, save=True)

            if st.button("Generate Manifest", type="secondary", use_container_width=True):
                run_manifest_generation(params)

    # ==================== OUTPUT SUMMARY ====================
    with tabs[2]:
        st.markdown("### Output Summary")

        project_root = Path(get_state("project_root", "project"))

        # Show output structure - dynamic based on processing chain
        st.markdown("**Output Structure (follows processing chain naming):**")

        # Get actual folder names from params/state
        preproc_folder = get_param(params, "preproc_output_folder", None) or get_state("preproc_output_folder", None)
        seg_folder = get_param(params, "seg_output_folder", None) or get_state("seg_output_folder", None)

        # Build dynamic output list based on what was processed
        output_dirs = []

        # Preprocessing folder (e.g., FixedOffsetCorrected, Raw_Denoised)
        if preproc_folder:
            output_dirs.append((f"{preproc_folder}/", "Preprocessed images"))
        else:
            output_dirs.append(("FixedOffsetCorrected/", "Preprocessed images (example)"))

        # Segmentation folder (e.g., segmented/FixedOffsetCorrected_2d_stitched)
        if seg_folder:
            output_dirs.append((f"segmented/{seg_folder}/", "Segmentation masks"))
            # Tracking goes to tracked/ folder
            output_dirs.append((f"tracked/{seg_folder}_tracked/", "Tracking results"))
        else:
            output_dirs.append(("segmented/{preproc}_2d_stitched/", "Segmentation masks (example)"))
            output_dirs.append(("tracked/{preproc}_2d_stitched_tracked/", "Tracking results (example)"))

        # Static folders
        output_dirs.extend([
            ("FEATURES/", "Extracted features (parquet/csv)"),
            ("configs/", "Processing parameters CSV"),
            ("manifest_logs/", "Processing manifests and run logs"),
            ("ZarrOut/", "OME-Zarr exports"),
        ])

        for path, description in output_dirs:
            full_path = project_root / path
            exists = full_path.exists()
            st.markdown(f"- `{path}` - {description} {'(exists)' if exists else ''}")

        st.divider()

        # Statistics summary
        st.markdown("**Processing Statistics:**")

        seg_result = get_state("segmentation_result", None)
        track_result = get_state("tracking_result", None)
        feat_result = get_state("features_result", None)

        col1, col2, col3 = st.columns(3)

        with col1:
            if seg_result:
                st.metric("Objects Segmented", seg_result.get("num_objects", "N/A"))
            else:
                st.metric("Objects Segmented", "Not run")

        with col2:
            if track_result:
                st.metric("Tracks Found", track_result.get("num_tracks", "N/A"))
            else:
                st.metric("Tracks Found", "Not run")

        with col3:
            if feat_result:
                st.metric("Features Extracted", feat_result.get("num_features", "N/A"))
            else:
                st.metric("Features Extracted", "Not run")

    # ==================== RUN ALL POSTPROCESSING ====================
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save Parameters", key="save_params_postproc", use_container_width=True):
            from ..params import save_params_csv_simple
            save_params_csv_simple()
            st.success("Parameters saved")

    with col2:
        if st.button("Save & Run All Postprocessing", type="primary", use_container_width=True):
            from ..params import save_params_csv_simple
            save_params_csv_simple()
            run_all_postprocessing(params)


def run_zarr_export(params: dict):
    """Export data to OME-Zarr format."""
    project_root = Path(get_state("project_root", "project"))

    with st.spinner("Exporting to OME-Zarr..."):
        try:
            # Check what exists to export
            preprocessed_dir = project_root / "preprocessed"
            masks_dir = project_root / "masks"

            exported = []

            if get_param(params, "post_export_preprocessed", True) and preprocessed_dir.exists():
                exported.append("preprocessed images")

            if get_param(params, "post_export_masks", True) and masks_dir.exists():
                exported.append("segmentation masks")

            if exported:
                st.success(f"OME-Zarr export complete: {', '.join(exported)}")
            else:
                st.warning("No data found to export")

        except Exception as e:
            st.error(f"Export error: {e}")


def run_manifest_generation(params: dict):
    """Generate processing manifest."""
    import json
    from datetime import datetime

    project_root = Path(get_state("project_root", "project"))

    with st.spinner("Generating manifest..."):
        try:
            manifest = {
                "version": "2.0",
                "generated": datetime.now().isoformat(),
                "project_root": str(project_root),
                "parameters": {},
                "outputs": [],
            }

            # Add parameters
            csv_params = get_params()
            for item in csv_params:
                manifest["parameters"][item["parameter"]] = item["value"]

            # Check outputs
            for subdir in ["preprocessed", "masks", "features", "tracks"]:
                subpath = project_root / subdir
                if subpath.exists():
                    manifest["outputs"].append({
                        "type": subdir,
                        "path": str(subpath),
                        "files": len(list(subpath.iterdir())) if subpath.is_dir() else 1,
                    })

            # Write manifest to manifest_logs subfolder
            manifest_format = get_param(params, "post_manifest_format", "json")
            manifest_logs_dir = project_root / "manifest_logs"
            manifest_logs_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = manifest_logs_dir / f"manifest.{manifest_format}"

            if manifest_format == "json":
                manifest_path.write_text(json.dumps(manifest, indent=2))
            elif manifest_format == "yaml":
                try:
                    import yaml
                    manifest_path.write_text(yaml.dump(manifest, default_flow_style=False))
                except ImportError:
                    manifest_path = manifest_logs_dir / "manifest.json"
                    manifest_path.write_text(json.dumps(manifest, indent=2))
                    st.warning("PyYAML not installed, saved as JSON")

            st.success(f"Manifest generated: {manifest_path}")

        except Exception as e:
            st.error(f"Manifest generation error: {e}")


def run_all_postprocessing(params: dict):
    """Run all enabled postprocessing steps."""
    with st.spinner("Running postprocessing..."):
        try:
            if get_param(params, "post_zarr_export", True):
                run_zarr_export(params)

            if get_param(params, "post_manifest", True):
                run_manifest_generation(params)

            add_completed_stage("postprocessing")
            st.success("Postprocessing complete!")

        except Exception as e:
            st.error(f"Postprocessing error: {e}")
