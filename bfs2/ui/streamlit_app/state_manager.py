"""
BFS2 Centralized State Manager.

Single source of truth flow:
    CSV (disk) -> StateManager.initialize() -> st.session_state[key] -> widgets
    widgets -> on_change callback -> StateManager.on_widget_change() -> params dict + CSV

Rules enforced by this module:
1. CSV is the persistent source of truth
2. session_state[key] is the runtime source of truth (loaded from CSV on init)
3. Widgets read from session_state via key= (Streamlit manages the binding)
4. Widgets write to CSV via on_change callbacks through this manager
5. No widget should use both value= and key= simultaneously
6. No widget should capture its return value for state mutation

Usage in pages:
    from bfs2.ui.streamlit_app.state_manager import sm

    # Widget creation (replaces double-bind pattern):
    sm.checkbox("Run nuclei segmentation", "seg_run_nuclei", default=True)
    sm.number_input("Flow threshold", "seg_nuclei_flow_threshold",
                    default=0.4, min_value=0.0, max_value=3.0, step=0.1)
    sm.selectbox("Model", "seg_model_nuc", default="nuclei",
                 options=["nuclei", "cyto3", "tissuenet_cp3"])

    # Read current value (for conditional logic):
    if sm.get("seg_run_nuclei"):
        ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from .params import get_param, get_params, set_param


def _ensure_session_key(key: str, value: Any) -> None:
    """Set session_state[key] only if not already present.

    This is safe to call before widget instantiation. It will NOT
    overwrite a value that Streamlit has already set from a previous
    widget interaction (which persists across reruns via the key).
    """
    if key not in st.session_state:
        st.session_state[key] = value


def _find_matching_option(value: Any, options: list) -> Any | None:
    """Find matching option using type-tolerant comparison.

    CSV values and sync_widget_state_from_params may produce different
    types than the widget's options list (e.g., int 2 vs string "2",
    or float 0.4 vs string "0.4"). This function tries direct identity
    first, then falls back to string comparison.

    Returns the matching option from the list (preserving its type),
    or None if no match found.
    """
    if value in options:
        return value
    # Fallback: compare as strings
    str_value = str(value).strip()
    for opt in options:
        if str(opt).strip() == str_value:
            return opt
    return None


def _coerce_number_args(
    value: Any,
    min_value: Any,
    max_value: Any,
    step: Any,
) -> tuple[Any, Any, Any, Any]:
    """Normalize numeric widget args to a single type.

    Streamlit's ``number_input`` and ``slider`` raise
    ``StreamlitMixedNumericTypesError`` if ``value``/``min_value``/``max_value``/
    ``step`` are a mix of ``int`` and ``float``. This happens in practice when a
    widget was previously persisted to session_state or CSV with one numeric
    type but the caller now passes bounds of the other type (e.g. an int
    ``value`` together with ``min_value=10.0``).

    If any argument is a ``float`` the rest are cast to ``float``; otherwise
    everything is cast to ``int``. ``None`` values are preserved. Booleans are
    left untouched — treating them as numbers would silently convert ``True``
    to ``1.0``.
    """

    def is_number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    numbers = [v for v in (value, min_value, max_value, step) if is_number(v)]
    if not numbers:
        return value, min_value, max_value, step

    has_float = any(isinstance(v, float) for v in numbers)

    def cast(v: Any) -> Any:
        if v is None or not is_number(v):
            return v
        return float(v) if has_float else int(v)

    return cast(value), cast(min_value), cast(max_value), cast(step)


def _make_on_change(param_name: str, widget_key: str | None = None) -> Callable[[], None]:
    """Create an on_change callback that syncs widget value to CSV.

    The callback reads the NEW value from st.session_state[widget_key]
    (which Streamlit updates BEFORE calling the callback) and writes it
    to the params dict + CSV via set_param().

    Args:
        param_name: The parameter name in the CSV.
        widget_key: The widget's key= value. If None, same as param_name.
    """
    wk = widget_key or param_name

    def _callback() -> None:
        # During a CSV reload pass the widgets are being re-rendered with their
        # new values from disk. Streamlit can fire spurious on_change events in
        # this window before its internal widget cache catches up to the new
        # st.session_state value, and the callback would then read the OLD
        # cached value and overwrite the just-loaded CSV — a data-loss bug.
        # The flag is set by params.load_params_csv_simple / reload_params_from_csv
        # / init_params and cleared at the end of app.main().
        if st.session_state.get("_widget_callbacks_paused", False):
            return
        if wk not in st.session_state:
            return
        new_value = st.session_state[wk]
        # Convert to CSV-compatible string representation
        if isinstance(new_value, bool):
            str_value = str(new_value).lower()
        elif isinstance(new_value, list):
            str_value = ",".join(str(v) for v in new_value)
        elif new_value is None:
            str_value = ""
        else:
            str_value = str(new_value)
        import logging as _log_mod

        _log_mod.getLogger("bfs2.widget_sync").info(
            "ON_CHANGE: %s widget=%r -> writing '%s' to CSV", param_name, new_value, str_value
        )
        set_param(param_name, str_value, save=True)

    return _callback


class StateManager:
    """Centralized widget state management for BFS2.

    This class provides widget creation methods that follow Streamlit's
    recommended pattern: key= for state binding, on_change for persistence.
    No value= parameter is used, eliminating the double-bind desync bug.
    """

    # ------------------------------------------------------------------ #
    # Core accessors
    # ------------------------------------------------------------------ #

    def get(self, key: str, default: Any = None) -> Any:
        """Get current value from session_state (runtime source of truth)."""
        return st.session_state.get(key, default)

    def initialize_key(
        self,
        key: str,
        default: Any,
        *,
        valid_values: list | None = None,
        param_name: str | None = None,
    ) -> None:
        """Initialize a session_state key from CSV params.

        Sets the key in session_state from the CSV params dict. Does NOT
        delete the key — deletion is handled by individual widget methods
        right before widget creation, so only actually-rendered widgets
        get their cache broken. Non-rendered pages keep their keys intact.

        Args:
            key: The session_state / widget key.
            default: Fallback if not in CSV.
            valid_values: If provided, validates loaded value is in this list.
            param_name: CSV parameter name if different from key.
        """

        params = get_params()
        csv_name = param_name or key
        loaded = get_param(params, csv_name, default)

        # Validate against allowed values with type-tolerant comparison
        if valid_values is not None:
            match = _find_matching_option(loaded, valid_values)
            loaded = match if match is not None else default

        st.session_state[key] = loaded

    # ------------------------------------------------------------------ #
    # Widget wrappers — canonical pattern (no value=, no return capture)
    # ------------------------------------------------------------------ #

    def checkbox(
        self,
        label: str,
        key: str,
        *,
        default: bool = False,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
    ) -> None:
        """Create a checkbox bound to st.session_state[key].

        Uses Streamlit's documented bound-widget pattern: write the desired
        value to st.session_state[key] before rendering, then render with
        only key= (no value=). This avoids the widget-cache desync that the
        previous del+value= pattern caused on CSV reload.
        """
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)
        cb = on_change or _make_on_change(csv_name, key)
        st.checkbox(
            label,
            key=key,
            on_change=cb,
            help=help,
            disabled=disabled,
            label_visibility=label_visibility,
        )

    def number_input(
        self,
        label: str,
        key: str,
        *,
        default: int | float = 0,
        min_value: int | float | None = None,
        max_value: int | float | None = None,
        step: int | float | None = None,
        format: str | None = None,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
    ) -> None:
        """Create a number_input bound to st.session_state[key]."""
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)

        # Clamp initialized value to min/max bounds
        current = st.session_state.get(key, default)
        if min_value is not None and current < min_value:
            current = min_value
        if max_value is not None and current > max_value:
            current = max_value

        # Coerce all numeric arguments to a single type. Streamlit's
        # number_input rejects mixed int/float for value/min/max/step, and the
        # value we read from session_state may not match the float/int of the
        # declared bounds if it was persisted under a different default type.
        current, min_value, max_value, step = _coerce_number_args(current, min_value, max_value, step)

        # Write the clamped+coerced value back so the bound widget displays it.
        st.session_state[key] = current

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if min_value is not None:
            kwargs["min_value"] = min_value
        if max_value is not None:
            kwargs["max_value"] = max_value
        if step is not None:
            kwargs["step"] = step
        if format is not None:
            kwargs["format"] = format

        st.number_input(label, **kwargs)

    def slider(
        self,
        label: str,
        key: str,
        *,
        default: int | float = 0,
        min_value: int | float | None = None,
        max_value: int | float | None = None,
        step: int | float | None = None,
        format: str | None = None,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
    ) -> None:
        """Create a slider bound to st.session_state[key]."""
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)

        current = st.session_state.get(key, default)
        if min_value is not None and current < min_value:
            current = min_value
        if max_value is not None and current > max_value:
            current = max_value

        # Coerce to a single numeric type to avoid
        # StreamlitMixedNumericTypesError when session_state holds a value
        # whose type disagrees with the declared bounds.
        current, min_value, max_value, step = _coerce_number_args(current, min_value, max_value, step)

        # Write the clamped+coerced value back so the bound widget displays it.
        st.session_state[key] = current

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if min_value is not None:
            kwargs["min_value"] = min_value
        if max_value is not None:
            kwargs["max_value"] = max_value
        if step is not None:
            kwargs["step"] = step
        if format is not None:
            kwargs["format"] = format

        st.slider(label, **kwargs)

    def selectbox(
        self,
        label: str,
        key: str,
        *,
        options: list,
        default: Any = None,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
        format_func: Callable | None = None,
        placeholder: str | None = None,
    ) -> None:
        """Create a selectbox bound to st.session_state[key].

        The initial value is loaded from CSV. If the loaded value is not
        in the options list, falls back to default (or first option).
        """
        csv_name = param_name or key
        fallback = default if default is not None else (options[0] if options else None)
        self.initialize_key(key, fallback, valid_values=options, param_name=csv_name)

        # Resolve current to a value that's actually in options (type-tolerant).
        current = st.session_state.get(key, fallback)
        match = _find_matching_option(current, options)
        resolved = match if match is not None else (options[0] if options else fallback)

        # Bind the resolved value so Streamlit selects the right option.
        st.session_state[key] = resolved

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "options": options,
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if format_func is not None:
            kwargs["format_func"] = format_func
        if placeholder is not None:
            kwargs["placeholder"] = placeholder

        st.selectbox(label, **kwargs)

    def radio(
        self,
        label: str,
        key: str,
        *,
        options: list,
        default: Any = None,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        horizontal: bool = False,
        disabled: bool = False,
        label_visibility: str = "visible",
        captions: list[str] | None = None,
        format_func: Callable | None = None,
    ) -> None:
        """Create a radio bound to st.session_state[key]."""
        csv_name = param_name or key
        fallback = default if default is not None else (options[0] if options else None)
        self.initialize_key(key, fallback, valid_values=options, param_name=csv_name)

        current = st.session_state.get(key, fallback)
        match = _find_matching_option(current, options)
        resolved = match if match is not None else (options[0] if options else fallback)

        # Bind the resolved value so Streamlit selects the right option.
        st.session_state[key] = resolved

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "options": options,
            "key": key,
            "on_change": cb,
            "horizontal": horizontal,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if captions is not None:
            kwargs["captions"] = captions
        if format_func is not None:
            kwargs["format_func"] = format_func

        st.radio(label, **kwargs)

    def multiselect(
        self,
        label: str,
        key: str,
        *,
        options: list,
        default: list | None = None,
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
        max_selections: int | None = None,
        placeholder: str | None = None,
    ) -> None:
        """Create a multiselect bound to st.session_state[key].

        CSV stores multiselect values as comma-separated strings.
        The on_change callback serializes back to CSV format.
        """
        csv_name = param_name or key
        fallback = default if default is not None else []

        # U29: widget-first semantics — once the widget exists in session state,
        # the user's live selection wins. The on_change callback already
        # serializes edits back to CSV, so re-reading CSV here would clobber the
        # in-progress selection on the next rerun.
        if key in st.session_state:
            current_val = st.session_state[key]
        else:
            # First render: seed from the CSV params dict.
            params = get_params()
            raw = get_param(params, csv_name, None)
            if raw is not None and str(raw).strip():
                parsed = [v.strip() for v in str(raw).split(",") if v.strip()]
                # Type-tolerant filter: typed options (e.g., int) won't match raw
                # CSV strings under strict membership, so resolve each parsed value
                # back to its original option object.
                loaded: list[Any] = []
                for raw_v in parsed:
                    match = _find_matching_option(raw_v, options)
                    if match is not None:
                        loaded.append(match)
                current_val = loaded if loaded else fallback
            else:
                current_val = st.session_state.get(key, fallback)

        # Validate current values are still in options (type-tolerant)
        if isinstance(current_val, list):
            valid = []
            for v in current_val:
                match = _find_matching_option(v, options)
                if match is not None:
                    valid.append(match)
            # Normalize comparison to avoid spurious updates from type differences
            # (e.g., int 2 vs str "2" would make valid != current_val even if logically equal)
            if [str(v) for v in valid] != [str(v) for v in current_val]:
                current_val = valid

        # Bind the resolved selection so the widget displays it.
        st.session_state[key] = current_val

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "options": options,
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if max_selections is not None:
            kwargs["max_selections"] = max_selections
        if placeholder is not None:
            kwargs["placeholder"] = placeholder

        st.multiselect(label, **kwargs)

    def text_input(
        self,
        label: str,
        key: str,
        *,
        default: str = "",
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
        max_chars: int | None = None,
        type: str = "default",
        placeholder: str | None = None,
    ) -> None:
        """Create a text_input bound to st.session_state[key]."""
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)

        # Force string type for the binding (CSV may persist non-string defaults).
        st.session_state[key] = str(st.session_state.get(key, default))

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
            "type": type,
        }
        if max_chars is not None:
            kwargs["max_chars"] = max_chars
        if placeholder is not None:
            kwargs["placeholder"] = placeholder

        st.text_input(label, **kwargs)

    def text_area(
        self,
        label: str,
        key: str,
        *,
        default: str = "",
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        height: int | None = None,
        max_chars: int | None = None,
        label_visibility: str = "visible",
    ) -> None:
        """Create a text_area bound to st.session_state[key]."""
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)

        # Force string type for the binding (CSV may persist non-string defaults).
        st.session_state[key] = str(st.session_state.get(key, default))

        cb = on_change or _make_on_change(csv_name, key)
        kwargs: dict[str, Any] = {
            "key": key,
            "on_change": cb,
            "help": help,
            "disabled": disabled,
            "label_visibility": label_visibility,
        }
        if height is not None:
            kwargs["height"] = height
        if max_chars is not None:
            kwargs["max_chars"] = max_chars

        st.text_area(label, **kwargs)

    def color_picker(
        self,
        label: str,
        key: str,
        *,
        default: str = "#000000",
        param_name: str | None = None,
        help: str | None = None,
        on_change: Callable[[], None] | None = None,
        disabled: bool = False,
        label_visibility: str = "visible",
    ) -> None:
        """Create a color_picker bound to st.session_state[key]."""
        csv_name = param_name or key
        self.initialize_key(key, default, param_name=csv_name)

        # Force string type for the binding (CSV may persist non-string defaults).
        st.session_state[key] = str(st.session_state.get(key, default))

        cb = on_change or _make_on_change(csv_name, key)
        st.color_picker(
            label,
            key=key,
            on_change=cb,
            help=help,
            disabled=disabled,
            label_visibility=label_visibility,
        )

    # ------------------------------------------------------------------ #
    # Bulk operations
    # ------------------------------------------------------------------ #

    def save_all(self) -> None:
        """Write ALL current session_state parameter values to CSV.

        Safety net for save buttons. Delegates to batch_update_params
        which handles the actual CSV write.
        """
        from .params import batch_update_params
        from .widget_collectors import collect_all_widgets

        widget_values = collect_all_widgets()
        batch_update_params(widget_values, save=True)


# Module-level singleton
sm = StateManager()
