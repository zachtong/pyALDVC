"""pyALDVC main window and application entry point (``al-dvc``, or ``al-dvc-gui``).

Layout: a left column with the volume list, the parameters and the run
controls; the three-plane slice viewer in the centre; result display and
export controls on the right. Every panel talks to one :class:`AppState` and
reacts to its signals, so the panels are independent of each other.
"""

from __future__ import annotations

import logging
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, Qt, QThread, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from al_dvc import __version__

from . import session_views
from .app_state import AppState, RunState
from .i18n import SUPPORTED_LANGUAGES, LanguageManager
from .kernel_warmup import START_DELAY_MS, KernelWarmup
from .panels.param_panel import ParamPanel
from .panels.results_panel import ResultsPanel
from .panels.run_panel import RunPanel
from .panels.view3d import View3DPanel
from .panels.viewer import SliceViewer
from .panels.volume_panel import VolumePanel
from .session import SESSION_SUFFIX
from .session_ops import SessionOps
from .settings_store import SETTINGS_ORG, gui_settings, settings_are_private, use_private_settings
from .sticky_headers import StickyHeadersOverlay
from .theme import SIDE_COLUMN, THEMES, current_theme
from .theme_manager import apply_title_bar, connect_theme, startup_theme, theme_manager
from .widgets import ConsoleLog

logger = logging.getLogger(__name__)

SESSION_FILTER = f"pyALDVC session (*{SESSION_SUFFIX})"
LEFT_MIN_WIDTH = 420  # px: the widest row of the left column fits beside the scrollbar without clipping
RIGHT_MIN_WIDTH = 340
MIN_WINDOW_WIDTH = 1200
# px: left, centre, right at the start and after Reset window layout; the centre takes what the window
# leaves (658 px of a 1440 px window: the viewer's controls on one line)
DEFAULT_COLUMNS = (LEFT_MIN_WIDTH + 20, 760, RIGHT_MIN_WIDTH)
MIN_WINDOW_HEIGHT = 680
MAX_RECENT = 8
SETTLE_TIMEOUT_MS = 60_000  # how long the window waits for its workers to stop before it refuses to close


class _Section(QWidget):
    """A titled block of the left column."""

    def __init__(self, title: str, body: QWidget) -> None:
        super().__init__()
        self.label = QLabel(title)
        self.label.setObjectName("sectionTitle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.label)
        layout.addWidget(body)


class MainWindow(QMainWindow):
    """The application window."""

    def __init__(self, state: AppState | None = None) -> None:
        super().__init__()
        self.state = state or AppState()
        apply_title_bar(self)
        self.resize(1440, 900)

        self.volume_panel = VolumePanel(self.state)
        self.param_panel = ParamPanel(self.state)
        self.run_panel = RunPanel(self.state)
        self.viewer = SliceViewer(self.state)
        self.view3d = View3DPanel(self.state)
        self.center_tabs = QTabWidget()
        self.center_tabs.setObjectName("viewTabs")
        self.center_tabs.tabBar().setExpanding(True)
        self.center_tabs.addTab(self.viewer, "")
        self.center_tabs.addTab(self.view3d, "")
        self.results_panel = ResultsPanel(self.state)

        self.console = ConsoleLog()
        self._sections = {
            "volumes": _Section("", self.volume_panel),
            "roi": _Section("", self.viewer.mask_tools),
            "parameters": _Section("", self.param_panel),
            "run": _Section("", self.run_panel),
        }
        # left column: data and parameters (scrolls; wide enough for every button row)
        left_body = QWidget()
        left_layout = QVBoxLayout(left_body)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self._sections["volumes"])
        left_layout.addWidget(self._sections["roi"])
        left_layout.addWidget(self._sections["parameters"])
        left_layout.addStretch(1)
        left = QScrollArea()
        left.setObjectName(SIDE_COLUMN)  # the light theme sets the side columns apart in grey
        left.setWidgetResizable(True)
        left.setWidget(left_body)
        left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left.setMinimumWidth(LEFT_MIN_WIDTH)
        self.sticky_headers = StickyHeadersOverlay(left, [self._sections[k] for k in ("volumes", "roi", "parameters")])
        # right column: run controls on top, results in the middle, the console at the bottom (pyALDIC layout)
        right = QWidget()
        right.setObjectName(SIDE_COLUMN)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_layout.addWidget(self._sections["run"])
        results_scroll = QScrollArea()
        results_scroll.setWidgetResizable(True)
        results_scroll.setWidget(self.results_panel)
        results_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_layout.addWidget(results_scroll, 1)
        console_box = QWidget()
        console_layout = QVBoxLayout(console_box)
        console_layout.setContentsMargins(8, 0, 8, 6)
        console_layout.addWidget(self.console)
        right_layout.addWidget(console_box, 0)
        right.setMinimumWidth(RIGHT_MIN_WIDTH)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.center_tabs)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes(list(DEFAULT_COLUMNS))
        self.setCentralWidget(splitter)
        self._splitter = splitter
        self._left_column = left
        self._right_column = right
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self.state.log_message.connect(self.console.append_log)
        self.results_panel.post_processing_requested.connect(self._on_post_processing)
        self.results_panel.texture_requested.connect(self._on_texture)
        self.results_panel.export_requested.connect(self._on_export_requested)

        self._actions: dict[str, QAction] = {}
        self._menus = {}
        self._build_menu_bar()
        self.state.progress_updated.connect(lambda _f, msg: self.statusBar().showMessage(msg))
        self._backend = None  # BackendStatus, probed after the start
        self.sessions = SessionOps(self)  # saving and opening sessions, with a progress bar in the status bar
        self.closing = False  # set while the window closes: a session read meanwhile is not applied
        self._backend_label = QLabel()
        self._backend_label.setObjectName("hint")
        self.statusBar().addPermanentWidget(self._backend_label)
        self.state.run_state_changed.connect(self._on_run_state_changed)
        self.state.log_message.connect(self._on_log_message)
        self.volume_panel.session_dropped.connect(lambda path: self.open_session_path(path, wait=False))
        self.setAcceptDrops(True)  # a session file dropped anywhere on the window opens it
        self.retranslate_ui()
        self._fit_left_column()
        QTimer.singleShot(START_DELAY_MS + 1500, self._refresh_backend)
        self.state.log(self.tr("Welcome. Add volumes, draw a region of interest, set parameters, run, then strain or export."))

    # ------------------------------------------------------------------ messages
    @property
    def headless(self) -> bool:
        """True under the offscreen platform (tests, self-test): dialogs would block forever."""
        app = QApplication.instance()
        return app is not None and app.platformName() == "offscreen"

    def _message(self, kind: str, title: str, text: str) -> bool:
        """Show a dialog, or log it when headless. ``question`` returns the answer (headless: True)."""
        if self.headless:
            self.state.log(f"{title}: {text}", "warning" if kind in ("warning", "critical") else "info")
            return True
        if kind == "question":
            return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes
        getattr(QMessageBox, kind)(self, title, text)
        return True

    # ------------------------------------------------------------------ menus
    def _build_menu_bar(self) -> None:
        bar = self.menuBar()
        self._menus["file"] = bar.addMenu("")
        for key, slot in [
            ("new", self._on_new_session),
            ("open", self._on_open_session),
            ("save", lambda: self._on_save_session()),
            ("save_as", lambda: self._on_save_session_as()),
            ("add_volumes", self.volume_panel._on_add_files),
            ("batch", self._on_batch),
            ("exit", self.close),
        ]:
            act = QAction(self)
            act.triggered.connect(slot)
            std = {
                "new": QKeySequence.StandardKey.New,
                "open": QKeySequence.StandardKey.Open,
                "save": QKeySequence.StandardKey.Save,
            }
            if key in std:
                act.setShortcut(std[key])
            elif key == "save_as":
                act.setShortcut(QKeySequence("Ctrl+Shift+S"))
            self._actions[key] = act
            self._menus["file"].addAction(act)
            if key in ("save_as", "batch"):
                self._menus["file"].addSeparator()
            if key == "save_as":
                self._menus["recent"] = self._menus["file"].addMenu("")
                self._rebuild_recent_menu()
        self._menus["view"] = bar.addMenu("")
        for key, slot, shortcut in [
            ("left_column", self._toggle_left, "Ctrl+1"),
            ("right_column", self._toggle_right, "Ctrl+2"),
            ("reset_layout", self.reset_layout, ""),
        ]:
            act = QAction(self)
            act.triggered.connect(slot)
            if key != "reset_layout":
                act.setCheckable(True)
                act.setChecked(True)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            self._actions[key] = act
            self._menus["view"].addAction(act)
        self._build_settings_menu(bar)
        self._menus["analysis"] = bar.addMenu("")
        for key, slot, shortcut in [
            ("run", self.run_panel.start, "F5"),
            ("stop", self.run_panel.stop, "Esc"),
            ("post_processing", self._on_post_processing, "Ctrl+T"),
            ("texture", self._on_texture, "Ctrl+X"),
            ("export", self._on_export_requested, "Ctrl+E"),
        ]:
            act = QAction(self)
            act.triggered.connect(slot)
            act.setShortcut(QKeySequence(shortcut))
            self._actions[key] = act
            self._menus["analysis"].addAction(act)
            if key == "stop":
                self._menus["analysis"].addSeparator()
        self._menus["help"] = bar.addMenu("")
        for key, slot in [("texture_guide", self._on_guide), ("self_test", self._on_self_test), ("about", self._on_about)]:
            act = QAction(self)
            act.triggered.connect(slot)
            self._actions[key] = act
            self._menus["help"].addAction(act)
        self._sync_language_check()
        self._sync_theme_check()

    def _build_settings_menu(self, bar) -> None:
        """Settings: the theme, the language and the notifications, all remembered for the next start."""
        menu = self._menus["settings"] = bar.addMenu("")
        # theme names are set in retranslate_ui; language names are written in their own language, never translated
        self._choice_menu(menu, "theme", "theme", dict.fromkeys(THEMES, ""), self._on_theme_selected)
        self._choice_menu(menu, "language", "lang", SUPPORTED_LANGUAGES, self._on_language_selected)
        menu.addSeparator()
        act = QAction(self)
        act.setCheckable(True)
        act.setChecked(self.notifications_enabled)
        act.toggled.connect(self.set_notifications_enabled)
        self._actions["notify"] = act
        menu.addAction(act)
        connect_theme(self._on_theme_changed)

    def _choice_menu(self, parent, key: str, prefix: str, choices: dict[str, str], slot) -> None:
        """A submenu of exclusive checkable actions (``_actions["<prefix>_<code>"]``), one per ``choices`` entry."""
        self._menus[key] = parent.addMenu("")
        group = QActionGroup(self)
        group.setExclusive(True)
        for code, text in choices.items():
            act = QAction(text, self)
            act.setCheckable(True)
            act.setData(code)
            act.triggered.connect(lambda _c=False, c=code: slot(c))
            group.addAction(act)
            self._menus[key].addAction(act)
            self._actions[f"{prefix}_{code}"] = act

    def _on_theme_selected(self, name: str) -> None:
        theme_manager().set_theme(name)

    def _on_theme_changed(self, _name: str) -> None:
        self._sync_theme_check()

    def _sync_theme_check(self) -> None:
        name = current_theme()
        for key in THEMES:
            self._actions[f"theme_{key}"].setChecked(key == name)

    def _refresh_backend(self) -> None:
        """Backend line in the parameter panel and a permanent status-bar label ("GPU: <name>" or "CPU")."""
        from .backend_status import ERROR, backend_status

        self._backend = backend_status()
        self.param_panel.refresh_backend_status(self._backend)
        self._show_backend()
        if self._backend.case == ERROR:  # the console keeps the reason where it can be copied into a report
            self.state.log(
                self.tr("The GPU backend did not start, the CPU runs: {reason}").format(reason=self._backend.reason),
                "warning",
            )

    def _show_backend(self) -> None:
        if getattr(self, "_backend", None) is None:  # not probed yet: the label stays empty
            return
        from .backend_status import describe

        text = describe(self._backend)
        self._backend_label.setText(text.label)
        self._backend_label.setToolTip(text.tooltip)

    # ------------------------------------------------------------------ recent sessions
    def recent_sessions(self) -> list[str]:
        value = gui_settings().value("recent_sessions", [])
        if isinstance(value, str):
            value = [value]
        return [str(p) for p in (value or []) if p][:MAX_RECENT]

    def remember_session(self, path) -> None:
        items = [str(path)] + [p for p in self.recent_sessions() if p != str(path)]
        gui_settings().setValue("recent_sessions", items[:MAX_RECENT])
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        menu = self._menus.get("recent")
        if menu is None:
            return
        menu.clear()
        recent = self.recent_sessions()
        for p in recent:
            act = menu.addAction(Path(p).name)
            act.setToolTip(p)
            act.triggered.connect(lambda _c=False, path=p: self.open_session_path(path, wait=False))
        menu.setEnabled(bool(recent))

    def _sync_language_check(self) -> None:
        mgr = _language_manager()
        code = mgr.code if mgr is not None else "en"
        for key, act in self._actions.items():
            if key.startswith("lang_"):
                act.setChecked(key == f"lang_{code}")

    def _on_language_selected(self, code: str) -> None:
        mgr = _language_manager()
        if mgr is not None:
            mgr.load(code)

    # ------------------------------------------------------------------ sessions
    def _refuse_while_running(self, what: str) -> bool:
        """True (and a message) when a run is active: the session it was started from must stay on screen."""
        if not self.state.busy:
            return False
        self._message("warning", what, self.tr("A run is in progress. Stop it before changing the session."))
        return True

    def _refuse_while_session_busy(self, what: str) -> bool:
        """True (and a message) while a session is being saved or opened: one session job at a time."""
        if not self.sessions.busy:
            return False
        self._message("warning", what, self.tr("A session is being saved or opened. Wait until it is done."))
        return True

    def confirm_discard(self, title: str) -> bool:
        """Unsaved changes: offer Save / Discard / Cancel; True when the caller may replace the document."""
        if not self.state.dirty:
            return True
        if self.headless:
            self.state.log(f"{title}: unsaved edits discarded (headless)", "warning")
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(self.tr("The session has unsaved changes (volumes, region of interest, parameters or results)."))
        box.setInformativeText(self.tr("Save them first?"))
        box.setStandardButtons(
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            self._on_save_session(wait=True)
            return not self.state.dirty  # a cancelled file dialog or a failed save leaves the changes unsaved: stay
        return answer == QMessageBox.StandardButton.Discard

    def _on_new_session(self) -> None:
        what = self.tr("New session")
        if self._refuse_while_running(what) or self._refuse_while_session_busy(what) or not self.confirm_discard(what):
            return
        self.state.reset()
        self.setWindowTitle(f"pyALDVC {__version__}")

    def _on_open_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Open session"), "", SESSION_FILTER)
        if path:
            self.open_session_path(path, wait=False)

    def open_session_path(self, path: str, wait: bool = True) -> list[str] | None:
        """Open the session at ``path`` (read on a worker thread, then applied). With ``wait`` (scripts, tests, the
        batch dialog) the saved paths of the volumes still missing once it is open, else None at once."""
        what = self.tr("Open session")
        if self._refuse_while_running(what) or self._refuse_while_session_busy(what) or not self.confirm_discard(what):
            return []
        return self.sessions.open(path, wait=wait)

    def locate_volumes_folder(self, missing: str) -> str | None:
        """The folder the user points at for the missing volumes of a session being opened (None: not asked or
        cancelled)."""
        return self.sessions.ask_folder(missing)

    def _on_save_session(self, wait: bool = False) -> None:
        if self.state.session_path is None:
            self._on_save_session_as(wait)
        else:
            self.save_session_path(self.state.session_path, wait=wait)

    def _on_save_session_as(self, wait: bool = False) -> None:
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save session"), "", SESSION_FILTER)
        if path:
            self.save_session_path(path, wait=wait)

    def save_session_path(self, path: str | Path, wait: bool = True) -> Path | None:
        """Save the session to ``path`` on a worker thread. With ``wait`` the path written (None on failure), else
        None at once (the status bar shows the progress, the console the outcome)."""
        if self._refuse_while_session_busy(self.tr("Save session")):
            return None
        return self.sessions.save(path, wait=wait)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        if any(u.toLocalFile().lower().endswith(SESSION_SUFFIX) for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        for url in event.mimeData().urls():
            if url.toLocalFile().lower().endswith(SESSION_SUFFIX):
                event.acceptProposedAction()
                self.open_session_path(url.toLocalFile(), wait=False)
                return

    # ------------------------------------------------------------------ layout
    def _fit_left_column(self) -> None:
        """The left column is at least as wide as its widest row (fonts, language and DPI decide that),
        so no button or table column is ever cut off at the right edge."""
        body = self._left_column.widget()
        needed = body.minimumSizeHint().width() + self._left_column.verticalScrollBar().sizeHint().width() + 4
        self._left_column.setMinimumWidth(max(LEFT_MIN_WIDTH, needed))

    def _toggle_left(self, visible: bool) -> None:
        self._left_column.setVisible(bool(visible))

    def _toggle_right(self, visible: bool) -> None:
        self._right_column.setVisible(bool(visible))

    def reset_layout(self) -> None:
        """Default column widths and both columns visible (also clears the remembered geometry)."""
        for key in ("left_column", "right_column"):
            self._actions[key].setChecked(True)
        self._left_column.setVisible(True)
        self._right_column.setVisible(True)
        self._splitter.setSizes(list(DEFAULT_COLUMNS))
        self.resize(1440, 900)
        gui_settings().remove("main")

    def restore_layout(self) -> None:
        """Window geometry and splitter sizes from the previous session (QSettings), when any."""
        settings = gui_settings()
        geometry = settings.value("main/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        sizes = settings.value("main/splitter")
        if sizes:
            try:
                self._splitter.setSizes([int(s) for s in sizes])
            except (TypeError, ValueError):
                pass

    def save_layout(self) -> None:
        settings = gui_settings()
        settings.setValue("main/geometry", self.saveGeometry())
        settings.setValue("main/splitter", [int(s) for s in self._splitter.sizes()])

    def open_statistics(self):
        """The post-processing window on its Analysis tab (statistics of the result)."""
        window = self.open_strain_window()
        window.show_tab("analysis")
        return window

    def open_strain_window(self):
        """The (single) post-processing window, created on first use and raised afterwards.

        It holds the strain and the statistics of the result, one tab each, and opens on the tab last shown
        (the strain tab the first time): the window is hidden when closed, not destroyed.
        """
        from .strain_window import StrainWindow

        window = getattr(self, "strain_window", None)
        if window is None:
            window = StrainWindow(self.state)  # no parent: an independent window, not pinned above this one
            self.strain_window = window
            self._place_window(window)
            window.export_requested.connect(lambda: self.open_export_dialog(preselect_strain=True))
            session_views.restore_post(window, session_views.take_post(self.state))  # what a session left for it
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _on_post_processing(self) -> None:
        self.open_strain_window()

    def open_texture_window(self):
        """The (single) texture analysis window, created on first use and raised afterwards."""
        from .texture_window import TextureWindow

        window = getattr(self, "texture_window", None)
        if window is None:
            window = TextureWindow(self.state)
            self.texture_window = window
            window.guide_requested.connect(self.open_guide_window)
            self._place_window(window)
            settings, data = session_views.take_texture(self.state)
            if settings is not None or data is not None:
                session_views.restore_texture(window, settings, data)  # what a session left for it
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _on_texture(self) -> None:
        self.open_texture_window()

    def open_guide_window(self):
        """The (single) texture analysis guide, created on first use and raised afterwards."""
        from .guide_window import GuideWindow

        window = getattr(self, "guide_window", None)
        if window is None:
            window = GuideWindow()
            self.guide_window = window
            self._place_window(window)
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _on_guide(self) -> None:
        self.open_guide_window()

    def _place_window(self, window) -> None:
        """A new independent window opens offset from this one, with the theme's title bar."""
        apply_title_bar(window)
        window.move(self.pos() + QPoint(48, 48))

    def open_export_dialog(self, preselect_strain: bool = False):
        """The (single) export dialog, created on first use and raised afterwards."""
        from .dialogs.export_dialog import ExportDialog

        dialog = getattr(self, "export_dialog", None)
        if dialog is None:
            dialog = ExportDialog(self.state, self, preselect_strain=preselect_strain)
            self.export_dialog = dialog
        elif preselect_strain and hasattr(dialog, "preselect_strain"):
            dialog.preselect_strain()
        dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _on_export_requested(self) -> None:
        """Export entry point shared by the results panel, the menu and the strain window."""
        if self.state.results is None:
            self.state.log(self.tr("Nothing to export yet: run an analysis first."), "warning")
            return
        self.open_export_dialog()

    def open_batch_dialog(self):
        """The (single) batch dialog, created on first use and shown non-modally."""
        from .dialogs.batch_dialog import BatchDialog

        dialog = getattr(self, "batch_dialog", None)
        if dialog is None:
            dialog = BatchDialog(self.state, self, open_session=self.open_session_path)
            self.batch_dialog = dialog
        dialog.show()
        dialog.raise_()
        return dialog

    def _on_batch(self) -> None:
        self.open_batch_dialog()

    def _on_self_test(self) -> None:
        from .self_test import run_self_test

        report = Path(self.state.output_dir) / "self_test.txt"
        ok = run_self_test(report) == 0
        self._message(
            "information",
            self.tr("Self-test"),
            (self.tr("All checks passed.") if ok else self.tr("Some checks failed.")) + f"\n{report}",
        )

    def _on_about(self) -> None:
        self._message(
            "about",
            self.tr("About pyALDVC"),
            self.tr(
                "pyALDVC {version}\nAugmented Lagrangian Digital Volume Correlation.\n"
                "https://github.com/zachtong/pyALDVC\nBSD 3-Clause license."
            ).format(version=__version__),
        )

    # ------------------------------------------------------------------ events
    def _on_run_state_changed(self, state: RunState) -> None:
        suffix = {RunState.RUNNING: self.tr(" [running]"), RunState.STOPPING: self.tr(" [stopping]")}.get(state, "")
        base = f"pyALDVC {__version__}"
        if self.state.session_path is not None:
            base += f" - {self.state.session_path.name}"
        self.setWindowTitle(base + suffix)

    def _on_log_message(self, message: str, level: str) -> None:
        if level == "error":
            self.statusBar().showMessage(message, 10000)
        elif level == "success":
            self.statusBar().showMessage(message, 15000)
            self.notify(message)

    def notify(self, message: str) -> None:
        """A finished task: flash the taskbar and, when the user wants it, show a non-modal message box."""
        from PySide6.QtWidgets import QApplication

        QApplication.alert(self)
        if not self.notifications_enabled or self.headless:
            return
        from PySide6.QtWidgets import QMessageBox

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(self.tr("pyALDVC: task finished"))
        box.setText(message)
        box.setWindowModality(Qt.WindowModality.NonModal)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        box.show()
        self._last_notification = box

    @property
    def notifications_enabled(self) -> bool:
        return bool(gui_settings().value("ui/notify", True, type=bool))

    def set_notifications_enabled(self, enabled: bool) -> None:
        gui_settings().setValue("ui/notify", bool(enabled))
        act = self._actions.get("notify")
        if act is not None and act.isChecked() != bool(enabled):
            act.setChecked(bool(enabled))

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
            for panel in (
                self.volume_panel,
                self.param_panel,
                self.run_panel,
                self.viewer,
                self.view3d,
                self.results_panel,
                self.console,
            ):
                panel.retranslate_ui()
            window = getattr(self, "strain_window", None)
            if window is not None:
                window.retranslate_ui()
            texture = getattr(self, "texture_window", None)
            if texture is not None:
                texture.retranslate_ui()
            guide = getattr(self, "guide_window", None)
            if guide is not None:
                guide.retranslate_ui()
            dialog = getattr(self, "export_dialog", None)
            if dialog is not None:
                dialog.retranslate_ui()
        super().changeEvent(event)

    def _workers(self) -> list[tuple[str, object, object]]:
        """(name, is_running, request_stop) of every background job the window may own."""
        jobs = []
        batch = getattr(self, "batch_dialog", None)
        if batch is not None:
            jobs.append(("batch", lambda: bool(batch.running), batch.stop))
        jobs.append(
            (
                "run",
                lambda: self.run_panel._worker is not None and self.run_panel._worker.isRunning(),
                self.run_panel.stop,
            )
        )
        for attr in ("strain_window", "texture_window"):
            window = getattr(self, attr, None)
            if window is not None:
                jobs.append((attr, window._is_running, window.cancel))
        post = getattr(self, "strain_window", None)
        if post is not None and hasattr(post, "analysis"):
            jobs.append(("statistics", post.analysis.is_running, post.analysis.cancel))
        jobs.append(("automatic mask", self.state.auto_mask_thread_running, self.state.cancel_auto_mask))
        jobs.append(("mask search", self.state.finder.thread_running, self.state.finder.cancel))
        jobs.append(("saving the mask", self.state.save_mask_thread_running, lambda: None))  # a write finishes its file
        jobs.append(("recording", self.view3d.recording, self.view3d.cancel_recording))
        jobs.append(("session", lambda: self.sessions.busy, lambda: None))  # a session file is finished, never cut
        export = getattr(self, "export_dialog", None)
        if export is not None and hasattr(export, "is_busy"):
            jobs.append(("export", lambda: bool(export.is_busy), lambda: None))  # an export finishes its files
        return jobs

    def settle_workers(self, timeout_ms: int = SETTLE_TIMEOUT_MS) -> list[str]:
        """Ask every background job to stop and wait for the threads while the window stays responsive.
        Returns the names of the jobs still running when the time is up."""
        jobs = self._workers()
        for _name, running, stop in jobs:
            if running():
                stop()
        deadline = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < deadline:
            pending = [name for name, running, _stop in jobs if running()]
            if not pending:
                return []
            QApplication.processEvents()
            QThread.msleep(50)
        return [name for name, running, _stop in jobs if running()]

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self.headless:
            self.save_layout()
        if self.state.busy:
            if not self._message("question", self.tr("Analysis running"), self.tr("A run is in progress. Stop it and close?")):
                event.ignore()
                return
        if not self.confirm_discard(self.tr("Exit")):
            event.ignore()
            return
        self.closing = True  # a session still being read is not applied to a closing window
        pending = self.settle_workers()
        if pending:
            self.closing = False
            # a thread that does not stop must not be destroyed under the running code: the window stays
            self._message(
                "warning",
                self.tr("Still working"),
                self.tr("These jobs did not stop in time: {jobs}. Wait for them, then close again.").format(
                    jobs=", ".join(pending)
                ),
            )
            event.ignore()
            return
        for attr in ("strain_window", "texture_window", "guide_window"):  # independent windows close with this one
            sub = getattr(self, attr, None)
            if sub is not None:
                sub.close()
        event.accept()

    def retranslate_ui(self) -> None:
        self._sections["volumes"].label.setText(self.tr("Volumes"))
        self._sections["parameters"].label.setText(self.tr("Parameters"))
        self._sections["run"].label.setText(self.tr("Run"))
        self._sections["roi"].label.setText(self.tr("Region of interest"))
        self.center_tabs.setTabText(0, self.tr("Slices"))
        self.center_tabs.setTabText(1, self.tr("3-D view"))
        self._menus["file"].setTitle(self.tr("&File"))
        self._menus["view"].setTitle(self.tr("&View"))
        self._menus["settings"].setTitle(self.tr("&Settings"))
        self._menus["theme"].setTitle(self.tr("Theme"))
        self._menus["language"].setTitle(self.tr("Language"))
        self._menus["recent"].setTitle(self.tr("Recent sessions"))
        self._menus["analysis"].setTitle(self.tr("&Analysis"))
        self._menus["help"].setTitle(self.tr("&Help"))
        texts = {
            "new": self.tr("New session"),
            "open": self.tr("Open session..."),
            "save": self.tr("Save session"),
            "save_as": self.tr("Save session as..."),
            "add_volumes": self.tr("Add volumes..."),
            "batch": self.tr("Batch run..."),
            "exit": self.tr("Exit"),
            "left_column": self.tr("Data and parameters column"),
            "right_column": self.tr("Results column"),
            "reset_layout": self.tr("Reset window layout"),
            "theme_dark": self.tr("Dark"),
            "theme_light": self.tr("Light"),
            "notify": self.tr("Notify when a task finishes"),
            "run": self.tr("Run AL-DVC"),
            "stop": self.tr("Stop"),
            "post_processing": self.tr("Post-processing..."),
            "texture": self.tr("Texture analysis..."),
            "export": self.tr("Export results..."),
            "texture_guide": self.tr("Texture analysis guide..."),
            "self_test": self.tr("Run self-test"),
            "about": self.tr("About pyALDVC"),
        }
        for key, text in texts.items():
            self._actions[key].setText(text)
        self._on_run_state_changed(self.state.run_state)
        self._sync_language_check()
        self._show_backend()
        if hasattr(self, "_left_column"):
            self._fit_left_column()
        dialog = getattr(self, "batch_dialog", None)
        if dialog is not None:
            dialog.retranslate_ui()


# ---------------------------------------------------------------------- application
def _language_manager() -> LanguageManager | None:
    app = QApplication.instance()
    return getattr(app, "_pyaldvc_lang_mgr", None) if app is not None else None


def configure_matplotlib() -> None:
    """Canvas fonts and sizes consistent with the Qt theme (Segoe UI / YaHei, small labels)."""
    import matplotlib

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "figure.dpi": 100,
        }
    )


def user_data_dir() -> Path:
    base = Path.home() / (".pyaldvc" if sys.platform != "win32" else "AppData/Local/pyALDVC")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _configure_logging() -> None:
    log_path = user_data_dir() / "pyaldvc.log"
    try:  # a native crash (VTK, a driver) leaves the Python stack of every thread next to the log
        import faulthandler

        crash_log = open(user_data_dir() / "pyaldvc_crash.log", "a", encoding="utf-8")  # noqa: SIM115 - kept open for life
        faulthandler.enable(file=crash_log, all_threads=True)
    except OSError:
        pass
    # A windowed (console-less) frozen executable has no standard streams.
    handlers: list[logging.Handler] = [logging.StreamHandler()] if sys.stderr is not None else []
    try:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)


def _global_exception_hook(exc_type, exc_value, exc_tb) -> None:
    text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logger.error("Unhandled exception:\n%s", text)
    app = QApplication.instance()
    if app is not None:
        QMessageBox.critical(None, "pyALDVC", f"{exc_type.__name__}: {exc_value}\n\n{text[-1500:]}")


def create_application(argv: list[str] | None = None) -> QApplication:
    """A configured ``QApplication`` (style, the saved theme's stylesheet, language)."""
    configure_matplotlib()
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    if app.platformName() == "offscreen" and not settings_are_private():
        use_private_settings()  # tests and report scripts: never the user's window layout, sessions or language
    app.setOrganizationName(SETTINGS_ORG)
    app.setApplicationName("pyALDVC")
    icon_path = Path(__file__).parent / "assets" / "pyALDVC.png"
    if icon_path.is_file():
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon_path)))
    app.setStyle("Fusion")
    theme_manager(app).set_theme(startup_theme(), persist=False)  # the last choice, before the first window is built
    if getattr(app, "_pyaldvc_lang_mgr", None) is None:
        mgr = LanguageManager(app)
        mgr.load(LanguageManager.resolve_language())
        app._pyaldvc_lang_mgr = mgr  # type: ignore[attr-defined]
    return app


def _session_path_from_argv(argv: list[str]) -> str | None:
    for arg in argv[1:]:
        if arg.endswith(SESSION_SUFFIX) and Path(arg).is_file():
            return arg
    return None


def main(argv: list[str] | None = None) -> int:
    """Launch the GUI (``al-dvc [session.aldvc] [--self-test]``; ``al-dvc-gui`` takes the same arguments)."""
    import multiprocessing

    multiprocessing.freeze_support()
    argv = list(sys.argv if argv is None else argv)
    if "--render-probe" in argv:  # a child of the self-test (see self_test.render_in_child)
        from .self_test import render_probe

        return render_probe()
    if "--self-test" in argv:
        from .self_test import run_self_test

        i = argv.index("--self-test")
        report = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else "pyaldvc_self_test.txt"
        return run_self_test(Path(report))
    _configure_logging()
    sys.excepthook = _global_exception_hook
    app = create_application(argv)
    window = MainWindow()
    window.show()
    warmup = KernelWarmup(window)
    warmup.compiled.connect(lambda s: window.state.log(window.tr("Kernels compiled in {s:.0f} s").format(s=s)))
    QTimer.singleShot(START_DELAY_MS, warmup.start)
    session = _session_path_from_argv(argv)
    if session:
        QTimer.singleShot(0, lambda: window.open_session_path(session, wait=False))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
