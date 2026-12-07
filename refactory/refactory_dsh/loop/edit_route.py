"""The run's edit route: "code" or "graph".

One object, queried by every site that behaves differently on the two routes.
Instantiated once per run from ``LoopConfig.edit_route`` and threaded through
the loop; no site inspects the string itself.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from refactory_dsh.optim.types import Candidate

ROUTES = ("code", "graph")


class EditRoute:
    """Which edit route a run uses."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        if name not in ROUTES:
            raise ValueError(
                f"edit_route must be one of {ROUTES!r}, got {name!r}")
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_code(self) -> bool:
        return self._name == "code"

    @property
    def is_graph(self) -> bool:
        return self._name == "graph"

    def __repr__(self) -> str:
        return f"EditRoute({self._name!r})"

    # ── graph-data context ────────────────────────────────────────────

    @contextmanager
    def graph_data(self) -> Iterator[None]:
        """On the graph route, enter ``on_graph_data()``; on code, a no-op."""
        if self.is_graph:
            from refactory_dsh.nn.core_ops import on_graph_data
            with on_graph_data():
                yield
        else:
            yield

    # ── per-site decisions ─────────────────────────────────────────────

    def require_state_from_code(self, candidate: Candidate) -> None:
        """Only the code route checks that a candidate's state matches its code."""
        if not self.is_code:
            return
        from refactory_dsh.code_edits import require_state_from_code
        require_state_from_code(candidate)

    def apply_edit(
        self,
        edit: dict[str, Any],
        state: dict[str, Any],
        source: str,
        class_name: str,
        package: str,
        *,
        knob_values: dict[str, Any] | None = None,
        source_file: str = "",
    ) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, Any]]:
        """Apply one edit, returning ``(state, source, reports, run_inputs)``.

        On the code route this patches source via ``apply_edit_via_code``; on the
        graph route this applies ``nn_edits.apply`` inside ``on_graph_data()`` and
        returns the source unchanged.
        """
        if self.is_code:
            from refactory_dsh.code_edits import apply_edit_via_code
            return apply_edit_via_code(
                edit, state, source, class_name, package,
                knob_values=knob_values, source_file=source_file)
        from refactory_dsh.nn import edits as nn_edits
        from refactory_dsh.nn.core_ops import on_graph_data
        reports: list[dict[str, Any]] = []
        with on_graph_data():
            state = nn_edits.apply(edit, state, edit_reports=reports)
        return state, source, reports, dict(knob_values or {})

    def precheck_edit(
        self,
        edit: dict[str, Any],
        state: dict[str, Any],
        source: str,
        class_name: str,
        package: str,
        *,
        knob_values: dict[str, Any] | None = None,
    ) -> str | None:
        """Precheck one edit. Code route plans on code; graph route plans on graph data."""
        from refactory_dsh.nn import edits as nn_edits

        if self.is_code:
            from refactory_dsh.code_edits import simulate_with_code
            try:
                with simulate_with_code(source, class_name, package=package,
                                        knob_values=knob_values):
                    return nn_edits.precheck(edit, state)
            except ValueError as exc:
                return str(exc) or type(exc).__name__
        from refactory_dsh.nn.core_ops import on_graph_data
        with on_graph_data():
            return nn_edits.precheck(edit, state)

    def refuse_no_source(self, index: int, steps: list[Any]) -> list[str] | None:
        """On the code route, refuse an edit when the candidate has no source.
        Graph route never refuses for missing source."""
        if self.is_code:
            return [_at("E-code-source: this candidate carries no source code, so "
                        "the edit has nothing to patch (edits change the harness's "
                        "code, never its graph)", index, steps)]
        return None

    def needs_seed_code(self) -> bool:
        """Whether the loop loads the seed's source file at init."""
        return self.is_code

    def candidate_needs_source(self) -> bool:
        """Whether candidates must carry source code."""
        return self.is_code


def _at(message: str, index: int | str, steps: list[Any]) -> str:
    if isinstance(index, str):
        return f"{index}: {message}" if index else message
    if len(steps) > 1:
        return f"edit {index + 1}/{len(steps)}: {message}"
    return message
