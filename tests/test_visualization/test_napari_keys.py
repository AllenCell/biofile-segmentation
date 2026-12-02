"""Key bindings fire once per press: napari 0.10 auto-repeats plain callbacks while a key is held."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from bfs2.visualization.napari_keys import single_shot

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_single_shot_runs_on_press_and_does_nothing_on_release():
    calls = []
    binding = single_shot(lambda viewer: calls.append(viewer))
    assert inspect.isgeneratorfunction(binding), "napari only drops repeats of generator bindings"
    gen = binding("viewer")
    next(gen)  # press
    assert calls == ["viewer"]
    with pytest.raises(StopIteration):
        next(gen)  # release
    assert calls == ["viewer"]


@pytest.mark.unit
def test_every_bind_key_in_bfs2_goes_through_single_shot():
    """A plain callback bound here repeats at the keyboard rate when its key is held."""
    unwrapped = []
    for path in (REPO / "bfs2").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "bind_key":
                callback = node.args[1] if len(node.args) > 1 else None
                is_wrapped = (
                    isinstance(callback, ast.Call)
                    and isinstance(callback.func, ast.Name)
                    and callback.func.id == "single_shot"
                )
                if not is_wrapped:
                    unwrapped.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not unwrapped, f"bind_key without single_shot: {unwrapped}"


def _key_event(char: str, *, repeat: bool):
    return SimpleNamespace(
        key=SimpleNamespace(name=char),
        modifiers=(),
        native=SimpleNamespace(isAutoRepeat=lambda: repeat),
        handled=False,
    )


@pytest.mark.parametrize(("wrap", "expected"), [(single_shot, 1), (lambda f: f, None)])
def test_holding_a_key_in_napari_fires_a_single_shot_binding_once(wrap, expected):
    """Press, three OS auto-repeats, release: the shape of holding K in crop review."""
    key_bindings = pytest.importorskip("napari.utils.key_bindings")

    class Provider(key_bindings.KeymapProvider):
        pass

    calls = []
    provider = Provider()
    provider.bind_key("k", wrap(lambda _p: calls.append(1)), overwrite=True)
    handler = key_bindings.KeymapHandler()
    handler.keymap_providers = [provider]

    handler.on_key_press(_key_event("k", repeat=False))
    for _ in range(3):
        handler.on_key_press(_key_event("k", repeat=True))
    handler.on_key_release(_key_event("k", repeat=False))

    if expected is None:
        # Documents the hazard on the installed napari: 0.10 repeats a plain callback,
        # 0.9 did not. single_shot must give 1 on both.
        assert len(calls) in (1, 4)
    else:
        assert len(calls) == expected
