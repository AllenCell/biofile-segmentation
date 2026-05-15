# Ralph Wiggum: BFS2 Refactor Verification Tests

Run this task with:
```bash
/ralph-wiggum:ralph-loop "Execute the BFS2 refactor verification task defined in ralph-refactor-tests.md" --max-iterations 20 --completion-promise "COMPLETE"
```

---

## Task: Verify BFS2 Refactored Pipeline with Full Test Coverage

Verify that the refactored BFS2 (3D Nuclei Segmentation, Tracking, and Feature Extraction Pipeline) has complete functionality and comprehensive test coverage.

### Requirements:
- All 6 core API functions must be implemented and testable
- All Request/Result types must be properly defined
- CLI commands must function correctly
- Module imports must work without circular dependencies
- Test coverage must be 80% or higher
- All existing tests must pass

### Core API Functions to Verify:

| Function | Module | Purpose |
|----------|--------|---------|
| `run_preprocessing` | bfs2.api | Image denoising, background subtraction |
| `run_segmentation` | bfs2.api | 3D nuclei segmentation with Cellpose |
| `run_tracking` | bfs2.api | Object tracking across timepoints |
| `run_features` | bfs2.api | Feature extraction from masks |
| `run_classification` | bfs2.api | Cell state classification |
| `run_pipeline` | bfs2.api | Full pipeline orchestration |

### Verification Steps:

**Step 1: Verify module imports**
```python
# Run in Python or pytest
from bfs2 import (
    run_preprocessing, run_segmentation, run_tracking,
    run_features, run_classification, run_pipeline,
    SegmentationRequest, TrackingRequest, FeatureRequest,
    ClassificationRequest, PipelineRequest, PreprocessRequest,
)
```
- All imports must succeed without errors
- No circular import issues

**Step 2: Run existing tests**
```bash
cd /mnt/c/dev/bfs_py3.13/BFS-refactor
pytest tests/ -v --tb=short
```
- All tests must pass
- Note any skipped tests and why

**Step 3: Verify module structure**
Each module must have:
- `bfs2/api.py` - All 6 API functions
- `bfs2/types/requests.py` - All Request dataclasses
- `bfs2/types/results.py` - All Result dataclasses
- `bfs2/cli.py` - CLI entry points
- `bfs2/exceptions.py` - Custom exceptions

**Step 4: Verify CLI commands**
```bash
python -m bfs2.cli --help
# Or if entry point is set:
bfs --help
```
Expected commands: segment, track, features, classify, pipeline

**Step 5: Check test coverage**
```bash
pytest tests/ --cov=bfs2 --cov-report=term-missing
```
- Coverage must be >= 80%
- Identify any uncovered critical paths

**Step 6: Add missing tests if needed**
If coverage gaps exist in critical paths:
1. Identify the uncovered functions/branches
2. Write unit tests for missing coverage
3. Add integration tests for API functions
4. Re-run coverage to verify improvement

### Test Categories to Verify:

1. **Unit Tests** (mark: @pytest.mark.unit)
   - Type validation for Request/Result classes
   - Parameter parsing and validation
   - Utility functions
   - Exception handling

2. **Integration Tests** (mark: @pytest.mark.integration)
   - API function execution with mock data
   - CLI command parsing
   - File I/O operations

3. **GPU Tests** (mark: @pytest.mark.gpu) - Skip if no GPU
   - GPU-accelerated feature extraction
   - CuPy backend operations

### Success Criteria:
- All pytest tests pass (0 failures)
- All imports succeed without circular dependency errors
- Test coverage >= 80% for bfs2 package
- CLI help commands work correctly
- All 6 API functions are callable
- All Request/Result types are properly typed
- No critical functionality is missing from refactor

### Failure Handling:
If after 10 iterations you cannot complete verification:
- Document which tests are failing with error messages
- List modules with import issues
- Identify missing functionality from legacy BFS
- Document coverage gaps with specific line numbers
- Suggest fixes or next steps

Output `<promise>COMPLETE</promise>` when all criteria are met.
Output `<promise>STUCK</promise>` if blocked after 10 iterations.

---

## Quick Commands Reference

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=bfs2 --cov-report=term-missing

# Run only unit tests
pytest tests/ -m unit -v

# Run specific module tests
pytest tests/test_api.py -v
pytest tests/test_cli.py -v

# Check imports
python -c "from bfs2 import run_segmentation; print('OK')"

# Check CLI
python -m bfs2.cli --help
```
