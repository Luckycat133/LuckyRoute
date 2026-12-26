"""Backwards-compatibility alias package for ``luckyroute`` (formerly ``moe_hotroute``)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import luckyroute as _luckyroute


class _LegacyAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("moe_hotroute."):
            real_name = "luckyroute." + fullname.split(".", 1)[1]
            try:
                real_spec = importlib.util.find_spec(real_name)
            except (ImportError, ValueError):
                return None
            if real_spec is None:
                return None
            is_pkg = real_spec.submodule_search_locations is not None
            return importlib.util.spec_from_loader(fullname, self, is_package=is_pkg)
        return None

    def create_module(self, spec):
        real_name = "luckyroute." + spec.name.split(".", 1)[1]
        mod = importlib.import_module(real_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        pass


if not any(isinstance(f, _LegacyAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LegacyAliasFinder())

__version__ = _luckyroute.__version__
__all__ = list(getattr(_luckyroute, "__all__", ["__version__"]))


def __getattr__(name: str):
    return getattr(_luckyroute, name)
