"""Make OpenPCDet importable without optional dataset packages we never use.

`import pcdet.datasets` imports every dataset loader, and the Argoverse-2 loader needs the
`av2` package at import time. This project only uses KITTI, so we register placeholder
modules for such packages before importing pcdet. Any real use of them raises an error.

Call install_stubs() before the first `import pcdet...`.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types

# optional dataset SDKs imported at module level by pcdet.datasets (Argoverse 2, nuScenes, Lyft, Waymo)
OPTIONAL = ("av2", "kornia", "nuscenes", "lyft_dataset_sdk", "waymo_open_dataset")
# pcdet sub-packages we never use and that cannot be stubbed from outside (Argoverse-2 compiles
# kornia code with torch.jit.script at import time), so the whole sub-package is replaced
SKIP_SUBPACKAGES = ("pcdet.datasets.argo2",)


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Placeholder(f"{self.__name__}.{name}")


class _Placeholder:
    """Stands in for any class/function imported from a stubbed package."""

    def __init__(self, name):
        self._name = name

    def __call__(self, *a, **k):
        raise RuntimeError(f"{self._name} is a stub: install the real package to use it")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Placeholder(f"{self._name}.{name}")

    def __mro_entries__(self, bases):      # allows `class X(stubbed.Base):`
        return (object,)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, roots, prefixes=()):
        self.roots = roots
        self.prefixes = prefixes

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.roots or \
                any(fullname == p or fullname.startswith(p + ".") for p in self.prefixes):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def install_stubs(roots=OPTIONAL, skip=SKIP_SUBPACKAGES) -> list[str]:
    """Stub optional packages that are not installed, plus unused pcdet sub-packages.

    Returns the names replaced by placeholders. Safe to call more than once.
    """
    if any(isinstance(f, _StubFinder) for f in sys.meta_path):
        return []
    missing = [r for r in roots if r not in sys.modules and importlib.util.find_spec(r) is None]
    sys.meta_path.insert(0, _StubFinder(set(missing), tuple(skip)))
    return missing + list(skip)
