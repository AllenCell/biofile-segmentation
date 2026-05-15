---
name: Bug Report
about: Report a bug or unexpected behavior in BFS2
title: "[BUG] "
labels: bug
assignees: ''
---

## Bug Description

A clear and concise description of what the bug is.

## To Reproduce

Steps to reproduce the behavior:
1. Load data from '...'
2. Run segmentation with '...'
3. See error

## Expected Behavior

A clear and concise description of what you expected to happen.

## Actual Behavior

What actually happened instead.

## Environment

**OS:** [e.g., Windows 10, Ubuntu 22.04, macOS 13]
**Python version:** [e.g., 3.10.12]
**BFS2 version/commit:** [e.g., v2.0.0 or commit hash]

**Dependencies:**
```bash
# Paste output of:
conda list | grep -E "cellpose|numpy|torch|streamlit"
```

**GPU (if applicable):**
- GPU Model: [e.g., NVIDIA RTX 3090]
- CUDA Version: [run `nvidia-smi`]
- Driver Version:

## Error Messages

```
Paste full error message and stack trace here
```

## Sample Data (if applicable)

- File format: [e.g., ND2, CZI, TIFF]
- Dimensions: [e.g., (T=10, Z=40, Y=512, X=512, C=2)]
- File size: [e.g., 2.5 GB]
- Can you share a small sample file? [Yes/No]

## Screenshots

If applicable, add screenshots to help explain your problem.

## Parameters Used

```python
# Paste parameters.csv content or relevant parameters
```

## Additional Context

Add any other context about the problem here.

## Logs

```
Paste relevant log output here
```

## Possible Solution (Optional)

If you have ideas on what might be causing this or how to fix it, please share.

## Checklist

- [ ] I have searched existing issues to ensure this is not a duplicate
- [ ] I have included the BFS2 version/commit
- [ ] I have included my environment details
- [ ] I have included error messages/stack traces
- [ ] I have included steps to reproduce
- [ ] I can provide sample data (or have described it)
