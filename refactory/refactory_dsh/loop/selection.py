
from __future__ import annotations

from refactory_dsh.loop.analysis import _AnalysisMixin  # noqa: F401
from refactory_dsh.loop.propose import _ProposeMixin  # noqa: F401
from refactory_dsh.loop.gating import _GatingMixin  # noqa: F401


class _SelectionMixin(_AnalysisMixin, _ProposeMixin, _GatingMixin):
    pass
