#!/usr/bin/env python3
"""PostToolUse hook to auto-format Python files after Edit/Write operations."""
import json
import subprocess
import sys


def main():
    try:
        # Read JSON input from stdin
        input_data = json.load(sys.stdin)

        # Only process Edit and Write tools
        tool_name = input_data.get("tool_name", "")
        if tool_name not in ("Edit", "Write"):
            return

        # Extract file path from tool_input
        tool_input = input_data.get("tool_input", {})
        file_path = tool_input.get("file_path", "")

        # Only format Python files
        if file_path and file_path.endswith(".py"):
            subprocess.run(
                ["ruff", "format", file_path],
                capture_output=True,
                timeout=5,
            )
    except json.JSONDecodeError:
        # No valid JSON input, skip
        pass
    except subprocess.TimeoutExpired:
        # Formatting took too long, skip
        pass
    except FileNotFoundError:
        # ruff not found, skip
        pass
    except Exception:
        # Any other error, fail silently
        pass


if __name__ == "__main__":
    main()
