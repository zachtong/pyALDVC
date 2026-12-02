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


def test_without_opengl_the_render_is_reported_not_failed(monkeypatch):
    """A build server without a GPU (the GitHub Windows runners) cannot render, and VTK crashes there: the render
    runs in a child process, and its failure is reported; the modules are still all checked."""
    monkeypatch.setattr(self_test, "render_in_child", lambda: (False, "exit code 3221225477"))
    text = self_test.check_view3d()
    assert "no off-screen render on this machine" in text and "3221225477" in text and "VTK modules present" in text


def test_the_render_probe_runs_as_a_child():
    rendered, detail = self_test.render_in_child()
    assert rendered, detail  # this machine has OpenGL (the test above covers one without)
    assert self_test._render_command()[-1] == self_test.RENDER_PROBE


def test_a_child_that_crashes_is_not_the_self_test(monkeypatch):
    import sys

    monkeypatch.setattr(self_test, "_render_command", lambda: [sys.executable, "-c", "import os; os._exit(3221225477 % 256)"])
    rendered, detail = self_test.render_in_child()
    assert not rendered and "exit code" in detail


def test_the_spec_probe_needs_no_render_and_collects_the_lazy_modules():
    """The probe that lists the modules for the bundle imports them; the render is a separate, optional probe.
    Run here exactly as the spec runs it."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    spec = (Path(__file__).resolve().parents[1] / "packaging" / "pyaldvc.spec").read_text(encoding="utf-8")
    start, end = spec.index("_PROBE_LIST = ("), spec.index("def _vtk_modules_in_use")
    namespace: dict = {}
    exec(spec[start:end], namespace)
    assert "screenshot" not in namespace["_PROBE_IMPORTS"] and "Plotter" not in namespace["_PROBE_IMPORTS"]
    out = subprocess.run([sys.executable, "-c", namespace["_PROBE_IMPORTS"]], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    modules = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(view3d_scene.pyvista_lazy_modules()) <= set(modules)
