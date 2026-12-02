"""Render pytorch/TensorRT's toolchains/ci_workspaces/MODULE.bazel.tmpl.

Used by torch_tensorrt_windows.sh in place of envsubst (GNU gettext is not
reliably present on Windows). Every ``${NAME}`` in the template must be supplied:
an unknown placeholder fails the render instead of leaving a literal ``${...}``
path in MODULE.bazel, which Bazel would only reject much later -- or not at all,
for a URL. The variable set changes between releases (v2.14.0 dropped
CU_UPPERBOUND and added the TensorRT CUDA upper bounds), which is exactly the
drift this guards against.

Usage: python render_module_bazel.py <template> <output>   (values from the env)
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def render(template: str, values: Mapping[str, str]) -> str:
    """Substitute every ``${NAME}``; raise if any name has no non-empty value."""
    missing = sorted({m.group(1) for m in PLACEHOLDER.finditer(template) if not values.get(m.group(1))})
    if missing:
        raise ValueError(
            f"MODULE.bazel.tmpl uses {', '.join(missing)} but no value was provided. "
            "Export them before rendering (see torch_tensorrt_windows.sh)."
        )
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def main(argv: list[str]) -> int:
    template_path, output_path = argv
    text = render(Path(template_path).read_text(encoding="utf-8"), os.environ)
    Path(output_path).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
