"""The 3-D view's dependencies are required: a missing pyvista, or a VTK module pyvista loads on demand, is a
failure of the self-test, so that a bundle without them cannot pass its release check.

The portable Windows bundle of 1.2.1 lacked 33 of the VTK modules pyvista 0.48 imports on first use
(``vtkImagingSources`` among them): pyvista could not be imported, the 3-D tab showed an install hint, and
the self-test reported it as "[ok]" because it took pyvista for an optional dependency.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pyvista")

from al_dvc.gui import self_test, view3d_scene  # noqa: E402


def test_pyvista_lazy_modules_are_listed():
    modules = view3d_scene.pyvista_lazy_modules()
    assert "vtkmodules.vtkImagingSources" in modules  # the one 1.2.1 lacked
    assert "vtkmodules.vtkRenderingOpenGL2" in modules
    assert all(m.startswith("vtkmodules.") for m in modules) and modules == sorted(set(modules))
    assert len(modules) > 40


def test_every_lazy_module_imports_here():
    assert view3d_scene.missing_vtk_modules() == []


def test_a_missing_module_is_named(monkeypatch):
    import importlib

    real = importlib.import_module

    def without(name, *args, **kwargs):
        if name == "vtkmodules.vtkImagingSources":
            raise ImportError("not bundled")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", without)
    assert view3d_scene.missing_vtk_modules() == ["vtkmodules.vtkImagingSources"]
    with pytest.raises(self_test.CheckFailed, match="vtkImagingSources"):
        self_test.check_view3d()


def test_pyvista_that_cannot_be_imported_fails_the_self_test(monkeypatch):
    monkeypatch.setattr(view3d_scene, "import_error", lambda: "ImportError: Cannot import name 'vtkImageEllipsoidSource'")
    with pytest.raises(self_test.CheckFailed, match="vtkImageEllipsoidSource"):
        self_test.check_view3d()


def test_the_self_test_renders_when_everything_is_there():
    text = self_test.check_view3d()
    assert "off-screen render ok" in text and "VTK modules" in text
