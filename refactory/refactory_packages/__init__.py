"""Packages of modes.

Each subpackage is one package: a manifest in ``__init__.py`` naming its modes,
and Python modules holding the operations those modes call. The library in
``refactory_dsh`` never imports anything from here, and nothing in here is
reachable from the library by name.
"""
import os as _os

_extra = _os.environ.get("_REFACTORY_WORKSPACE_PATHS", "")
if _extra:
    for _p in _extra.split(_os.pathsep):
        if _p and _p not in __path__:
            __path__.append(_p)
