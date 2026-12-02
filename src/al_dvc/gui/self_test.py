"""Self-test of an installation: Qt, kernels, a small run through the GUI worker, exports.

``al-dvc --self-test`` (or Help > Run self-test) runs every check offscreen
and writes a short report. Exit code 0 means all checks passed.
"""

from __future__ import annotations

import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable


class CheckFailed(Exception):
    """A self-test check failed."""


def check_qt() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.platform == "win32":  # the offscreen platform has no font database of its own
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
    from PySide6 import QtCore

    from .app import create_application

    app = create_application([sys.argv[0]])
    from .theme import build_stylesheet

    if len(build_stylesheet()) < 1000:
        raise CheckFailed("stylesheet is empty")
    return f"PySide6 {QtCore.__version__}, Qt {QtCore.qVersion()}, style ok ({type(app).__name__})"


def check_numba() -> str:
    from al_dvc._numba_compat import HAS_NUMBA, JIT_CACHE, NUMBA_IMPORT_ERROR, get_num_threads

    if not HAS_NUMBA:
        raise CheckFailed(f"numba cannot be imported ({NUMBA_IMPORT_ERROR})")
    import numba

    return f"numba {numba.__version__}, {get_num_threads()} threads, cache {'on' if JIT_CACHE else 'off'}"


def check_languages() -> str:
    from .i18n import SUPPORTED_LANGUAGES, load_table

    counts = {code: len(load_table(code)) for code in SUPPORTED_LANGUAGES}
    for code, n in counts.items():
        if code != "en" and n == 0:
            raise CheckFailed(f"translation table for {code} is empty")
    return ", ".join(f"{code}: {n} strings" for code, n in counts.items())


def check_mini_run() -> str:
    """A small synthetic pair through the GUI worker, then a report export."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from al_dvc.synthetic import affine_displacement, generate_speckle_volume, warp_volume_lagrangian

    from .app import MainWindow, create_application

    create_application([sys.argv[0]])
    shape = (48, 52, 56)
    centre = tuple((s - 1) / 2 for s in shape[::-1])
    ref = generate_speckle_volume(shape, sigma=2.0, seed=3)
    dfm = warp_volume_lagrangian(ref, affine_displacement(np.diag([0.01, -0.005, 0.005]), (0.4, -0.3, 0.2), centre))
    window = MainWindow()
    window.state.set_volume_arrays([ref, dfm], ["reference", "deformed"])
    window.state.set_params(winsize=16, winstepsize=8, search_radius=4, admm_max_iter=2, verbose=False)
    with tempfile.TemporaryDirectory(prefix="pyaldvc_selftest_") as tmp:
        window.state.set_output_dir(tmp)
        window.state.write_checkpoints = False
        t0 = time.perf_counter()
        window.run_panel.start()
        if not window.run_panel.wait(300_000):
            raise CheckFailed("the pipeline worker did not finish within 5 minutes")
        for _ in range(20):
            QApplication.processEvents()
        result = window.state.results
        if result is None:
            raise CheckFailed("no result came back from the worker")
        fr = result.result_disp[0]
        from al_dvc.export.export_utils import converged_fraction

        conv = converged_fraction(result, fr) or 0.0
        if conv < 0.9:
            raise CheckFailed(f"only {100 * conv:.0f}% of the nodes converged")
        path = window.results_panel.export("report")
        if path is None or not Path(path).is_file():
            raise CheckFailed("report export failed")
        window.viewer.redraw()
        elapsed = time.perf_counter() - t0
    window.close()
    return f"{result.dvc_mesh.n_nodes} nodes, {100 * conv:.0f}% converged, report written, {elapsed:.1f} s"


def check_view3d() -> str:
    """Off-screen pyvista render, and every VTK module pyvista loads on demand.

    pyvista and pyvistaqt are required dependencies, so a missing one is a failure: the portable bundle of
    1.2.1 lacked VTK modules, its 3-D tab could not start, and this check, which took pyvista for optional,
    reported it as passed.
    """
    from . import view3d_scene

    reason = view3d_scene.import_error()
    if reason is not None:
        raise CheckFailed(f"pyvista cannot be imported ({reason})")
    missing = view3d_scene.missing_vtk_modules()
    if missing:
        shown = ", ".join(m.removeprefix("vtkmodules.") for m in missing[:8])
        more = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
        raise CheckFailed(f"{len(missing)} VTK module(s) pyvista loads on demand cannot be imported: {shown}{more}")
    import pyvista as pv
    from vtkmodules.vtkCommonCore import vtkVersion  # the 'vtk' facade package is not bundled

    n = len(view3d_scene.pyvista_lazy_modules())
    head = f"pyvista {pv.__version__}, VTK {vtkVersion.GetVTKVersion()}, {n} VTK modules present"
    rendered, detail = render_in_child()
    if not rendered:
        # a machine without OpenGL 3.2 (a build server without a GPU, some remote desktops) cannot render: VTK
        # crashes there rather than failing, hence the separate process. The modules are what a bundle can get
        # wrong, and they are all there; the 3-D tab needs OpenGL 3.2 on the machine it runs on.
        return f"{head}; no off-screen render on this machine (no OpenGL 3.2?): {detail}"
    return f"{head}, off-screen render ok"


RENDER_PROBE = "--render-probe"
RENDER_TIMEOUT_S = 180
BLANK_IMAGE = 3  # exit code of a render that produced a blank image


def render_probe() -> int:
    """``--render-probe``: render a cube off screen and exit 0 when the image is not blank. Run as a child of
    the self-test, so that a crash of VTK without OpenGL cannot take the self-test down with it."""
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=(96, 72))
    pl.add_mesh(pv.Cube(), color="orange")
    img = pl.screenshot(None, return_img=True)
    pl.close()
    if img is None or img.std() < 1.0:
        print("off-screen render produced a blank image", file=sys.stderr)
        return BLANK_IMAGE
    print("off-screen render ok")
    return 0


def _render_command() -> list[str]:
    if getattr(sys, "frozen", False):  # the bundle's own executable
        return [sys.executable, RENDER_PROBE]
    return [sys.executable, "-m", "al_dvc", RENDER_PROBE]


def render_in_child() -> tuple[bool, str]:
    """``(rendered, detail)`` of :func:`render_probe` run in a child process."""
    import subprocess

    env = {**os.environ, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen")}
    try:
        out = subprocess.run(_render_command(), capture_output=True, text=True, timeout=RENDER_TIMEOUT_S, env=env)
    except Exception as exc:  # timeout, or the executable could not start
        return False, f"{type(exc).__name__}: {exc}"
    if out.returncode == 0:
        return True, "ok"
    lines = [line for line in (out.stderr or out.stdout or "").strip().splitlines() if line.strip()]
    return False, f"exit code {out.returncode}" + (f", {lines[-1][:160]}" if lines else "")


def check_cuda() -> str:
    """Compute backend: the CUDA device when the optional backend works, else the CPU.

    The GPU is optional, so the portable version (CPU-only by design), a machine without the GPU backend
    and one without a CUDA device pass on the CPU kernels, with the same words as the parameter panel. A
    GPU backend that is installed and has a device but does not start is a broken install and fails: it
    used to pass as "CPU kernels" with a hint to install the very extra that was installed, which is how
    numba-cuda's clash with NumPy 2.5 went unnoticed on an RTX 5090.
    """
    from . import backend_status as bs

    status = bs.backend_status()
    if status.on_gpu:
        return f"GPU {status.device} (backend auto -> cuda)"
    text = bs.describe(status, translate=None)  # the report is in English
    if status.case in (bs.PORTABLE, bs.MISSING):
        return text.tooltip  # the full sentence, on one line
    if status.case == bs.NO_DEVICE:
        return f"{text.line} ({status.reason[:80]})"
    hint = ""
    if "row_stack" in status.reason:
        hint = ' -- NumPy 2.5 removed np.row_stack, which numba-cuda still uses: pip install "numpy<2.5"'
    raise CheckFailed(f"the GPU backend is installed but did not start: {status.reason}{hint}")


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("Qt and theme", check_qt),
    ("Numba kernels", check_numba),
    ("Translations", check_languages),
    ("3-D view (pyvista)", check_view3d),
    ("Compute backend", check_cuda),
    ("Mini run through the GUI worker", check_mini_run),
]


def run_self_test(report_path: str | Path | None = None) -> int:
    lines = [
        f"pyALDVC self-test  {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Python {sys.version.split()[0]} on {platform.platform()}",
        "",
    ]
    failures = 0
    for name, fn in CHECKS:
        try:
            detail = fn()
            lines.append(f"[ok]   {name}: {detail}")
        except Exception as exc:  # every failure is reported, none aborts the others
            failures += 1
            lines.append(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    lines.append("")
    lines.append("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    text = "\n".join(lines)
    print(text)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(text + "\n", encoding="utf-8")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(run_self_test(Path("pyaldvc_self_test.txt")))
