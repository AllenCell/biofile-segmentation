"""
Tests for bfs2.features module.

Test coverage:
- image_utils: Normalization, format conversion, file type detection
- image_readers: RawReader, MaskReader
- gpu_measurements: GPU label reductions (requires CuPy)
- measurement_pipeline: Timepoint processing
- integration: Full pipeline validation against original script
"""
