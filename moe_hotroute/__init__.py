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
            return importlib.util.spec_from_loader(fullname, self)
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

__all__ = getattr(_luckyroute, "__all__", [])


def __getattr__(name: str):
    return getattr(_luckyroute, name)
