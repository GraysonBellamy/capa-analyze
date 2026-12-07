"""Main window of the CAPA Analyzer.

A welcome page until a run or a project is open, then the workspaces as tabs:
Review, Channels, Mass & MLR, IR, Video (a run's), Compare and Export (a
project's groups and runs, available without a run), Specimens (the lab's
specimen database) and Instruments (the registry), both available without a
run from their menus.

The run list sits in a dock on the left while a project is open (View, Runs):
every run of the project and where it stands, Add runs, Process N runs (those
that need it) and Process N selected. Opening another run while the open one has
changes not applied asks first: Apply, Discard or Cancel.

Above the tabs, the changes bar lists the open run's changes not applied yet
(made on any tab) with Apply and Discard, or offers Process for a run with no
result. Every processing goes through one queue, a few runs at a time; Apply
puts the open run at its front. With no project open, Apply and Add runs offer
the most recent project first; opening a run already picks up the recent
project that holds it. The window title names the run and the project. The
open run's job shows in the status bar with its progress and a Cancel button,
the queue beside it with Cancel all, and closing the window while either runs
asks first. Closing with changes not applied asks first too, as does Discard
when it would drop more than one change.
"""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import (
    QByteArray,
    QEventLoop,
    QMimeData,
    QObject,
    QSettings,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from capa_analyze import __version__
from capa_analyze.app import diagnostics
from capa_analyze.app import inputs as app_inputs
from capa_analyze.app.inputs import FoundTable
from capa_analyze.app.scan import Found, Scan
from capa_analyze.app.session import Session
from capa_analyze.app.status import bundle_state
from capa_analyze.core.errors import CapaAnalyzeError, JobCancelledError
from capa_analyze.gui import links
from capa_analyze.gui.colours import apply_plot_colours
from capa_analyze.gui.icon import app_icon
from capa_analyze.gui.main import log_file
from capa_analyze.gui.messages import LOG
from capa_analyze.gui.units import TEMPERATURE
from capa_analyze.gui.viewmodels.compare import CompareModel
from capa_analyze.gui.viewmodels.export import ExportModel
from capa_analyze.gui.viewmodels.instruments import InstrumentsModel
from capa_analyze.gui.viewmodels.run import RunModel
from capa_analyze.gui.viewmodels.runs import RunsModel, Summary
from capa_analyze.gui.viewmodels.specimens import SpecimensModel
from capa_analyze.gui.widgets.add_runs_dialog import AddRunsDialog
from capa_analyze.gui.widgets.ask import ask
from capa_analyze.gui.widgets.band_tables_dialog import BandTablesDialog
from capa_analyze.gui.widgets.changes_bar import ChangesBar
from capa_analyze.gui.widgets.grouped_tabs import grouped_tab_widget
from capa_analyze.gui.widgets.job_panel import JobPanel
from capa_analyze.gui.widgets.list_dialog import ListDialog
from capa_analyze.gui.widgets.new_folder_dialog import ask_new_folder
from capa_analyze.gui.widgets.runs_panel import RunsPanel
from capa_analyze.gui.widgets.welcome import WelcomePage, short_version
from capa_analyze.gui.workspaces.channels import ChannelsWorkspace
from capa_analyze.gui.workspaces.compare import CompareWorkspace
from capa_analyze.gui.workspaces.export import ExportWorkspace
from capa_analyze.gui.workspaces.instruments import InstrumentsWorkspace
from capa_analyze.gui.workspaces.ir import IrWorkspace
from capa_analyze.gui.workspaces.mass import MassWorkspace
from capa_analyze.gui.workspaces.review import ReviewWorkspace
from capa_analyze.gui.workspaces.specimens import SpecimensWorkspace
from capa_analyze.gui.workspaces.video import VideoWorkspace
from capa_analyze.project.project import PROJECT_FILE

APP_TITLE = "CAPA Analyzer"


class _Relay(QObject):
    """Carries a background search's progress and end to the window's thread."""

    progress = Signal(int, int, str)
    done = Signal()


SHORTCUTS = (
    ("Ctrl+O", "Open a run"),
    ("Ctrl+Shift+O", "Open a project"),
    ("Ctrl+E", "Export (the Export tab)"),
    ("Ctrl+Return", "Apply the changes, or process the run"),
    ("Ctrl+Z, Ctrl+Y", "Undo and redo a region change (redo is Ctrl+Shift+Z on Linux)"),
    (
        "Ctrl+1 … Ctrl+9",
        "Review, Channels, Mass & MLR, IR, Video, Compare, Export, Specimens, Instruments",
    ),
    ("Left, Right", "Previous or next frame (IR and Video)"),
    ("Space", "Play or pause (IR and Video)"),
    ("Alt+arrows", "Move the region one pixel (with Shift, ten) on IR"),
    ("Enter", "Open the run selected in the Runs list"),
    ("F5", "Refresh the Runs list"),
    ("Ctrl+Q", "Quit"),
)
"""Every shortcut, as Help, Keyboard shortcuts lists them."""


def _first_size() -> QSize:
    """1400 × 900, or 90 % of the screen when that is smaller (a laptop)."""
    free = QGuiApplication.primaryScreen().availableGeometry()
    return QSize(min(1400, int(free.width() * 0.9)), min(900, int(free.height() * 0.9)))


class MainWindow(QMainWindow):
    """Top-level window: menus, the changes bar, the workspaces and the job panel."""

    def __init__(self, session: Session | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        apply_plot_colours()  # before any plot is made
        self.setWindowTitle(APP_TITLE)
        self.resize(_first_size())
        self.model = RunModel(session, self)
        self.review = ReviewWorkspace(self.model)
        self.channels = ChannelsWorkspace(self.model)
        self.mass = MassWorkspace(self.model)
        self.ir = IrWorkspace(self.model)
        self.video = VideoWorkspace(self.model)
        self.compare_model = CompareModel(self.model, self)
        self.compare = CompareWorkspace(self.compare_model)
        self.export_model = ExportModel(self.model, self)
        self.exports = ExportWorkspace(self.export_model)
        self.specimens_model = SpecimensModel(self.model.session, self)
        self.specimens = SpecimensWorkspace(self.specimens_model)
        self.specimens_model.load()
        self.instruments_model = InstrumentsModel(self.model, self)
        self.instruments = InstrumentsWorkspace(self.instruments_model)
        self.queue = self.model.queue
        self.runs_model = RunsModel(self.model.session, self.queue, self)
        self.runs = RunsPanel(self.runs_model)
        self.runs_dock = QDockWidget("Runs", self)
        self.runs_dock.setObjectName("runsDock")
        self.runs_dock.setWidget(self.runs)
        self.runs_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.runs_dock)
        self.runs_dock.hide()
        self.runs.openRequested.connect(self.open_run)
        self.runs.addRequested.connect(self.add_runs)
        self.runs.processNeededRequested.connect(self.process_needed)
        self.runs.processRequested.connect(self.process_runs)
        self.runs.cancelRequested.connect(self.cancel_runs)
        self.runs.findBundleRequested.connect(self.find_bundle)
        self.runs.averageRequested.connect(self.average_group)
        # Three groups: what belongs to the open run, to the project, to the lab.
        self.tabs = grouped_tab_widget({0: "Run", 5: "Project", 7: "Lab"})
        self.tabs.addTab(self.review, "Review")
        self.tabs.addTab(self.channels, "Channels")
        self.tabs.addTab(self.mass, "Mass && MLR")
        self.tabs.addTab(self.ir, "IR")
        self.tabs.addTab(self.video, "Video")
        self.tabs.addTab(self.compare, "Compare")
        self.tabs.addTab(self.exports, "Export")
        self.tabs.addTab(self.specimens, "Specimens")
        self.tabs.addTab(self.instruments, "Instruments")
        self._enable_run_tabs(False)
        self._enable_project_tabs()
        self.changes = ChangesBar(self.model)
        self.changes.applyRequested.connect(self.apply_changes)
        self.changes.discardRequested.connect(self.discard_changes)
        self.review.processRequested.connect(self.apply_changes)
        self.mass.showFindingsRequested.connect(self.show_findings)
        self.review.exportRequested.connect(self.show_export)
        self.mass.exportRequested.connect(self.show_export)
        self.main_page = QWidget()
        main_layout = QVBoxLayout(self.main_page)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(2)
        main_layout.addWidget(self.changes)
        main_layout.addWidget(self.tabs, 1)

        self.welcome = WelcomePage(APP_TITLE)
        self.welcome.openRunRequested.connect(self.choose_bundle)
        self.welcome.openProjectRequested.connect(self.choose_project)
        self.welcome.newProjectRequested.connect(self.choose_new_project)
        self.welcome.recentRunChosen.connect(self.open_bundle)
        self.welcome.recentProjectChosen.connect(self.open_project)
        self._show_recent()
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)

        self.pages = QStackedWidget()
        self.pages.addWidget(self.welcome)
        self.pages.addWidget(self.main_page)
        self.setCentralWidget(self.pages)

        self.jobs = JobPanel()
        self.statusBar().addPermanentWidget(self.jobs)
        self.jobs.cancelRequested.connect(self.model.cancel_job)
        self.queue_panel = JobPanel(cancel_text="Cancel all")
        self.queue_panel.cancel_button.setToolTip(
            "Stop every run being processed and drop the ones waiting; runs already "
            "processed keep their results"
        )
        self.statusBar().addPermanentWidget(self.queue_panel)
        self.queue_panel.cancelRequested.connect(self.queue.cancel_all)
        self.queue.changed.connect(self._show_queue)
        self.queue.progress.connect(lambda *_: self._show_queue())
        self.queue.drained.connect(self._queue_drained)
        self.model.resultChanged.connect(self.runs_model.refresh)
        self.compare_model.changed.connect(self.runs_model.refresh)
        self.model.jobStarted.connect(self.jobs.start)
        self.model.jobProgress.connect(self.jobs.progress)
        self.model.jobEnded.connect(self._job_ended)
        self.model.irFailed.connect(
            lambda message: self.say(f"IR frames unavailable: {message}", 0)
        )
        self.model.irReady.connect(
            lambda: self.statusBar().showMessage("IR frames ready", 4000)  # not worth keeping
        )
        self.model.projectChanged.connect(self._project_changed)

        self._build_menus()
        for menu in self.menuBar().findChildren(QMenu):
            menu.setToolTipsVisible(True)  # menus hide an action's hover text by default
        self._saved_tab: str | None = None
        self.restore_layout()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.open_action = QAction("&Open run…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.choose_bundle)
        file_menu.addAction(self.open_action)
        new_project = QAction("&New project…", self)
        new_project.triggered.connect(self.choose_new_project)
        file_menu.addAction(new_project)
        open_project = QAction("Open p&roject…", self)
        open_project.setShortcut("Ctrl+Shift+O")
        open_project.triggered.connect(self.choose_project)
        file_menu.addAction(open_project)
        self.recent_menu = file_menu.addMenu("Open recent pro&ject")
        self.recent_menu.aboutToShow.connect(self._fill_recent_projects)
        self.recent_runs_menu = file_menu.addMenu("Open recent r&un")
        self.recent_runs_menu.aboutToShow.connect(self._fill_recent_runs)
        self.add_runs_action = QAction("Add r&uns to project…", self)
        self.add_runs_action.triggered.connect(self.add_runs)
        file_menu.addAction(self.add_runs_action)
        self.band_tables_action = QAction("Import &band tables…", self)
        self.band_tables_action.setToolTip(
            "Import the cavity model's band tables from a folder, for runs whose recipe names them"
        )
        self.band_tables_action.triggered.connect(self.import_band_tables)
        file_menu.addAction(self.band_tables_action)
        file_menu.addSeparator()
        self.export_action = QAction("&Export…", self)
        self.export_action.setShortcut("Ctrl+E")
        self.export_action.setStatusTip("Choose what to export on the Export tab")
        self.export_action.triggered.connect(self.show_export)
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = self.menuBar().addMenu("&Edit")
        undo = self.model.undo_stack.createUndoAction(self, "&Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        undo.setStatusTip("Undo covers the region; other changes are dropped with Discard")
        redo = self.model.undo_stack.createRedoAction(self, "&Redo")
        redo.setStatusTip("Redo covers the region")
        redo.setShortcut(QKeySequence.StandardKey.Redo)
        edit_menu.addAction(undo)
        edit_menu.addAction(redo)

        view_menu = self.menuBar().addMenu("&View")
        runs_toggle = self.runs_dock.toggleViewAction()
        runs_toggle.setText("&Runs")
        view_menu.addAction(runs_toggle)
        refresh = QAction("Re&fresh runs", self)
        refresh.setShortcut(QKeySequence.StandardKey.Refresh)
        refresh.triggered.connect(self.runs_model.refresh)
        view_menu.addAction(refresh)
        units = view_menu.addMenu("&Temperatures")
        group = QActionGroup(self)
        self.unit_actions: dict[bool, QAction] = {}
        for kelvin, text in ((True, "In &kelvin (K)"), (False, "In degrees &Celsius (°C)")):
            action = QAction(text, self, checkable=True)
            action.setChecked(TEMPERATURE.kelvin == kelvin)
            action.triggered.connect(lambda _on=False, k=kelvin: TEMPERATURE.set_kelvin(k))
            group.addAction(action)
            units.addAction(action)
            self.unit_actions[kelvin] = action
        TEMPERATURE.changed.connect(self._unit_changed)  # a method: disconnected on close
        messages = QAction("&Messages", self)
        messages.setStatusTip("Every message of this session, including those that have gone")
        messages.triggered.connect(self.show_messages)
        view_menu.addAction(messages)
        view_menu.addSeparator()
        self.specimens_action = QAction("&Specimen database", self)
        self.specimens_action.triggered.connect(self.show_specimens)
        view_menu.addAction(self.specimens_action)
        self.instruments_action = QAction("&Instrument registry", self)
        self.instruments_action.triggered.connect(self.show_instruments)
        view_menu.addAction(self.instruments_action)

        # What acts on the open run, greyed until one is open.
        run_menu = self.menuBar().addMenu("&Run")
        self.apply_action = QAction("&Apply changes or process", self)
        self.apply_action.setShortcut("Ctrl+Return")
        self.apply_action.setStatusTip(
            "Apply the changes listed above the tabs, or process the run when it has none"
        )
        self.apply_action.triggered.connect(self.apply_changes)
        run_menu.addAction(self.apply_action)
        run_menu.addSeparator()
        self.add_action = QAction("&Add photos, masses or notes…", self)
        self.add_action.setStatusTip("Keep things made after the test with the run")
        self.add_action.triggered.connect(self.review.request_addition)
        run_menu.addAction(self.add_action)
        self.pack_action = QAction("&Pack IR file…", self)
        self.pack_action.setStatusTip("Write a lossless packed copy of the IR file into the run")
        self.pack_action.triggered.connect(self.review.request_pack)
        run_menu.addAction(self.pack_action)
        self._enable_run_actions()

        help_menu = self.menuBar().addMenu("&Help")
        for text, slot, tip in (
            ("&User guide", lambda: self.open_link(links.user_guide()), "Opens in your browser"),
            (
                "What the &findings mean",
                lambda: self.open_link(links.finding()),
                "Every finding, what it means and what to do; opens in your browser",
            ),
            (
                "&Instrument nomenclature",
                lambda: self.open_link(links.nomenclature()),
                "Standardized rig part names and cross-section drawings; opens in your browser",
            ),
            ("&Keyboard shortcuts", self.show_shortcuts, "Every key the app answers to"),
            ("&Report a problem…", self.report_problem, "Who to tell and what to include"),
            (
                "&Copy diagnostics",
                self.copy_diagnostics,
                "Copy the version and setup details a problem report needs",
            ),
        ):
            action = QAction(text, self)
            action.setStatusTip(tip)
            action.triggered.connect(slot)
            help_menu.addAction(action)
        help_menu.addSeparator()
        # Ctrl+1 to Ctrl+9: the tabs, in order.
        for i in range(self.tabs.count()):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self)
            shortcut.activated.connect(lambda i=i: self._go_to_tab(i))
        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # Opening

    def open_bundle(self, path: str | Path) -> bool:
        """Open a run bundle; report a problem in a dialog.

        When the open run has changes not applied, asks first whether to apply
        or discard them. Another run opens on the tab in view (Review when no
        run was open).
        """
        if not self._leave_open_run(Path(path)):
            return False
        had_run = self.model.has_run
        tab = self.tabs.currentWidget()
        try:
            self.model.open_bundle(path)
        except (CapaAnalyzeError, OSError) as exc:
            QMessageBox.warning(self, "The run could not be opened", str(exc))
            return False
        self._update_title()
        self._enable_run_tabs(True)
        self.pages.setCurrentWidget(self.main_page)
        if not had_run and self._saved_tab is not None:
            tab = self._workspace(self._saved_tab) or self.review  # the tab in view last time
            self._saved_tab = None
        if not (tab in self._run_tabs() and (had_run or tab is not self.review)):
            tab = self.review
        self.tabs.setCurrentWidget(tab)
        job = self.model.job
        if job is None or job.done:
            self.jobs.stop()
        else:
            self.jobs.start(job.spec.title)
        run = self.model.session.run
        self.runs.set_open_run(None if run is None else run.run_id)
        return True

    def _run_tabs(self) -> tuple[QWidget, ...]:
        return (self.review, self.channels, self.mass, self.ir, self.video)

    def _leave_open_run(self, path: Path) -> bool:
        """True when another run may be opened: no changes, or they were applied or
        discarded as the user chose."""
        m = self.model
        run = m.session.run
        if run is None or not m.changes or path.expanduser().absolute() == run.path:
            return True
        answer = self.ask_unapplied_changes(run.run_id, m.changes.describe())
        if answer == "apply":
            self.apply_changes()
            return not m.changes
        if answer == "discard":
            m.discard()
            return True
        return False

    def open_run(self, run_id: str) -> bool:
        """Open one of the project's runs (from the run list)."""
        run = self.model.session.run
        if run is not None and run.run_id == run_id:
            return True
        project = self.model.session.project
        location = None if project is None else project.location(run_id)
        if project is None or location is None:
            return False
        state = bundle_state(project, run_id)
        if state != "found":
            if self.ask_find_missing(run_id, location.path, state):
                self.find_bundle(run_id)
            return False
        return self.open_bundle(location.path)

    def _enable_run_tabs(self, on: bool) -> None:
        for widget in self._run_tabs():
            self._enable_tab(widget, on, "Open a run to use this tab (File, Open run)")
        self._enable_run_actions()

    def _enable_run_actions(self) -> None:
        """Grey what acts on the open run until one is open, and Export until a project is."""
        if not hasattr(self, "add_action"):
            return  # the menus are built after the tabs
        has_run = self.model.has_run
        for action in (self.add_action, self.pack_action, self.apply_action):
            action.setEnabled(has_run)
        self.export_action.setEnabled(self.model.has_project())

    def _enable_project_tabs(self) -> None:
        on = self.model.has_project()
        for widget in self._project_tabs():
            self._enable_tab(widget, on, "Open a project to use this tab (File, Open project)")
        self._enable_run_actions()

    def _enable_tab(self, widget: QWidget, on: bool, why_not: str) -> None:
        """Grey a tab or not; a greyed tab says on hover what it needs."""
        index = self.tabs.indexOf(widget)
        self.tabs.setTabEnabled(index, on)
        self.tabs.setTabToolTip(index, "" if on else why_not)

    def _project_tabs(self) -> tuple[QWidget, ...]:
        return (self.compare, self.exports)

    def show_project(self) -> None:
        """Show the project's workspaces; Compare when no run is open."""
        self._enable_project_tabs()
        self.pages.setCurrentWidget(self.main_page)
        if self.model.session.run is None:
            self.tabs.setCurrentWidget(self.compare)

    def show_export(self) -> None:
        """The one way to export: the Export tab, with the open run chosen."""
        if not self.model.has_project():
            self.show_error(
                "Nothing to export yet",
                "Exports are made from a project's results. Open a project, or process a "
                "run, first.",
            )
            return
        self.pages.setCurrentWidget(self.main_page)
        self.exports.load()
        run = self.model.session.run
        if run is not None:
            self.exports.choose("run", run.run_id)
        self.tabs.setCurrentWidget(self.exports)

    def show_findings(self) -> None:
        """Show the open run's findings, on Review."""
        self.tabs.setCurrentWidget(self.review)
        self.review.facts.show_findings()

    def show_specimens(self) -> None:
        """Show the Specimens workspace (no run needed)."""
        self.specimens_model.load()
        self.pages.setCurrentWidget(self.main_page)
        self.tabs.setCurrentWidget(self.specimens)

    def show_instruments(self) -> None:
        """Show the Instruments workspace (no run needed)."""
        self.instruments.refresh()
        self.pages.setCurrentWidget(self.main_page)
        self.tabs.setCurrentWidget(self.instruments)

    def choose_bundle(self) -> None:
        """Pick a bundle folder and open it."""
        recent = self.model.session.settings.recent()
        start = str(recent[0]) if recent else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open a run folder", start)
        if folder:
            self.open_bundle(folder)

    def choose_project(self) -> None:
        """Pick a project folder and open it."""
        folder = self.ask_existing_project()
        if folder is not None:
            self.open_project(folder)

    def open_project(self, folder: Path) -> bool:
        """Open a project folder; report a problem in a dialog."""
        try:
            self.model.open_project(folder)
        except CapaAnalyzeError as exc:
            QMessageBox.warning(self, "The project could not be opened", str(exc))
            return False
        self.show_project()
        return True

    def choose_new_project(self) -> None:
        """Name a new project folder and create it."""
        folder = self.ask_new_project_folder()
        if folder is not None:
            try:
                self.model.create_project(folder)
            except CapaAnalyzeError as exc:
                QMessageBox.warning(self, "The project could not be created", str(exc))
                return
            self.show_project()

    def _fill_recent_projects(self) -> None:
        self.recent_menu.clear()
        recent = self.model.session.settings.recent_projects()
        if not recent:
            none = self.recent_menu.addAction("No recent projects")
            none.setEnabled(False)
            return
        for folder in recent:
            action = self.recent_menu.addAction(f"{folder.name}    {folder}")
            action.triggered.connect(lambda _=False, f=folder: self.open_project(f))

    def _fill_recent_runs(self) -> None:
        self.recent_runs_menu.clear()
        recent = self.model.session.settings.recent()
        if not recent:
            none = self.recent_runs_menu.addAction("No recent runs")
            none.setEnabled(False)
            return
        for folder in recent:
            action = self.recent_runs_menu.addAction(f"{folder.name}    {folder}")
            action.triggered.connect(lambda _=False, f=folder: self.open_bundle(f))

    def _show_recent(self) -> None:
        settings = self.model.session.settings
        self.welcome.show_recent(settings.recent_projects(), settings.recent())

    def open_folder(self, path: Path) -> bool:
        """Open a folder: a project when it is one, else a run."""
        if (path / PROJECT_FILE).is_file():
            return self.open_project(path)
        return self.open_bundle(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Accept a run or project folder dragged onto the window."""
        if self._dropped_folder(event.mimeData()) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        """Open the run or project folder dropped onto the window."""
        folder = self._dropped_folder(event.mimeData())
        if folder is not None:
            event.acceptProposedAction()
            self.open_folder(folder)

    @staticmethod
    def _dropped_folder(data: QMimeData) -> Path | None:
        urls = data.urls() if data.hasUrls() else []
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return path if path.is_dir() else None

    def _project_changed(self) -> None:
        project = self.model.session.project
        self._enable_project_tabs()
        self.specimens_model.load()
        self._update_title()
        self.runs_model.refresh()
        if project is not None:
            self._show_runs()
            self.say(f"Project {project.config.name}: {project.root}", 10000)

    def _show_runs(self) -> None:
        if self.runs_dock.isHidden():
            self.runs_dock.show()
            width = self.runs.tree.header().length() + 40
            most = max(260, int(self.width() * 0.3))  # leave the tabs room on a laptop
            self.resizeDocks(
                [self.runs_dock], [min(max(width, 360), 520, most)], Qt.Orientation.Horizontal
            )

    def _update_title(self) -> None:
        session = self.model.session
        parts = [session.run.run_id] if session.run is not None else []
        if session.project is not None:
            parts.append(session.project.config.name)
        self.setWindowTitle(" — ".join([*parts, APP_TITLE]))

    # Processing

    def _ensure_project(self) -> bool:
        """True when a project is open, after asking for one if none was."""
        m = self.model
        if m.has_project():
            return True
        choice = self.ask_which_project()
        if choice is None:
            return False
        kind, folder = choice
        try:
            if kind == "open":
                m.open_project(folder)
            else:
                m.create_project(folder)
        except CapaAnalyzeError as exc:
            verb = "opened" if kind == "open" else "created"
            self.show_error(f"The project could not be {verb}", str(exc))
            return False
        return True

    def apply_changes(self) -> None:
        """Save the open run's changes and process it; ask for a project first if needed."""
        m = self.model
        if not m.has_run or not self._ensure_project():
            return
        try:
            m.apply()
        except CapaAnalyzeError as exc:
            self.show_error("The run could not be processed", str(exc))

    def discard_changes(self) -> None:
        """Drop the open run's changes; ask first when there is more than one."""
        changes = self.model.changes.describe()
        if len(changes) > 1 and not self.ask_discard(changes):
            return
        self.model.discard()

    # The project's runs

    def add_runs(self) -> None:
        """Search a folder for runs and add the ones chosen to the project."""
        if not self._ensure_project():
            return
        project = self.model.session.project
        assert project is not None
        folder = self.ask_runs_folder("Add runs from a folder")
        if folder is None:
            return
        found = self.scan_folder(folder)
        if found is None:
            return
        if not found.found:
            self.show_error("No runs found", f"No run was found under {folder}.")
            return
        chosen = self.ask_runs_to_add(found)
        if not chosen:
            return
        try:
            added = self.runs_model.add(chosen)
        except CapaAnalyzeError as exc:
            self.show_error("The runs could not be added", str(exc))
            return
        self._show_runs()
        self.compare_model.changed.emit()
        self.say(
            f"Added {len(added)} run{'s' if len(added) != 1 else ''} to {project.name}.", 10000
        )

    def import_band_tables(self) -> None:
        """Import the band tables in a folder, each for the project's run it names."""
        if not self._ensure_project():
            return
        project = self.model.session.project
        assert project is not None
        folder = self.ask_runs_folder("Import band tables from a folder")
        if folder is None:
            return
        try:
            found = app_inputs.find_band_tables(project, folder)
        except (CapaAnalyzeError, OSError) as exc:
            self.show_error("The folder could not be read", str(exc))
            return
        if not found:
            self.show_error("No band tables found", f"There is no .npz file in {folder}.")
            return
        chosen = self.ask_band_tables(folder, found)
        if not chosen:
            return
        try:
            stored = app_inputs.import_band_tables(project, chosen, reason=f"from {folder}")
        except (CapaAnalyzeError, OSError) as exc:
            self.show_error("The band tables could not be imported", str(exc))
            return
        self.runs_model.refresh()
        self.model.resultChanged.emit()
        n = len(stored)
        self.say(
            f"Imported {n} band table{'s' if n != 1 else ''}; a run uses its table when its "
            'recipe names it (ir.radiometry.background.provider = "band_table").',
            15000,
        )

    def ask_band_tables(self, folder: Path, found: list[FoundTable]) -> list[FoundTable] | None:
        """Which of the band tables found to import, or None."""
        dialog = BandTablesDialog(folder, found, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.chosen()

    def scan_folder(self, folder: Path) -> Scan | None:
        """Search a folder for runs in the background, with a progress dialog to cancel it."""
        relay = _Relay()
        cancel = threading.Event()
        result: dict[str, object] = {}
        dialog = QProgressDialog(f"Searching {folder}…", "Cancel", 0, 0, self)
        dialog.setWindowTitle("Searching for runs")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(500)
        dialog.canceled.connect(cancel.set)

        def show(done: int, total: int, path: str) -> None:
            dialog.setMaximum(total)
            dialog.setValue(done)
            if path:
                dialog.setLabelText(f"Reading {Path(path).name}")

        relay.progress.connect(show)

        def work() -> None:
            try:
                result["scan"] = self.runs_model.scan(folder, relay.progress.emit, cancel.is_set)
            except (JobCancelledError, CapaAnalyzeError, OSError) as exc:
                result["error"] = exc
            finally:
                relay.done.emit()

        loop = QEventLoop()
        relay.done.connect(loop.quit)
        thread = threading.Thread(target=work, name="search-runs", daemon=True)
        thread.start()
        loop.exec()
        thread.join()
        dialog.close()
        error = result.get("error")
        if isinstance(error, JobCancelledError):
            return None
        if error is not None:
            self.show_error("The folder could not be searched", str(error))
            return None
        found = result.get("scan")
        return found if isinstance(found, Scan) else None

    def find_bundle(self, run_id: str) -> None:
        """Search a folder for a run whose bundle moved, and record where it is now."""
        folder = self.ask_runs_folder(f"Find the run folder of {run_id}")
        if folder is None:
            return
        found = self.scan_folder(folder)
        if found is None:
            return
        copies = [f for f in found.found if f.run_id == run_id]
        usable = [f for f in copies if f.kind in ("moved", "other_copy")]
        if usable:
            self.runs_model.add([usable[0]])
            self.say(f"{run_id} is now at {usable[0].path}.", 10000)
        elif any(f.kind == "known" for f in copies):
            self.say(f"{run_id} is already where the project saw it.", 10000)
        elif copies:
            self.show_error("Not the same copy", f"{copies[0].path}: {copies[0].note}.")
        else:
            self.show_error("Not found", f"No run folder of {run_id} was found under {folder}.")

    def process_needed(self, groups: list[str] | None = None) -> None:
        """Process the runs of the groups (every group by default) that need it, then
        average the groups."""
        status = self.runs_model.status
        if status is None:
            return
        chosen = list(status.groups) if groups is None else list(groups)
        self._process(self.runs_model.needed(chosen), chosen)

    def process_runs(self, run_ids: list[str]) -> None:
        """Process the runs chosen (no averaging after)."""
        self._process([r for r in run_ids if not self.queue.active(r)], None)

    def _process(self, run_ids: list[str], groups: list[str] | None) -> None:
        settings = self.model.session.settings
        if len(run_ids) > 1:
            seconds = self.runs_model.estimate(run_ids, 1)
            jobs = self.ask_process_many(len(run_ids), settings.process_jobs(), seconds)
            if jobs is None:
                return
            settings.set_process_jobs(jobs)
        self.queue.limit = settings.process_jobs()
        try:
            self.runs_model.process(run_ids, average=groups)
        except CapaAnalyzeError as exc:
            self.show_error("The run could not be processed", str(exc))

    def cancel_runs(self, run_ids: list[str]) -> None:
        """Take runs out of the queue, or stop them while they process."""
        for run_id in run_ids:
            self.queue.cancel(run_id)

    def average_group(self, group_id: str) -> None:
        """Average a group now."""
        try:
            outcome = self.runs_model.average(group_id)
        except CapaAnalyzeError as exc:
            self.show_error("The group could not be averaged", str(exc))
            return
        self.compare_model.changed.emit()
        state = "reused" if outcome.reused else "new"
        self.say(f"Averaged {group_id}: {outcome.result.rev_id} ({state}).", 10000)

    def _show_queue(self) -> None:
        summary = self.queue.summary
        if summary is None or not self.queue.busy:
            self.queue_panel.stop()
            return
        run = self.model.session.run
        others = [r for r in self.queue.running if run is None or r != run.run_id]
        others += [i.run_id for i in self.queue.pending if run is None or i.run_id != run.run_id]
        if summary.total <= 1 and not others and not summary.groups:
            self.queue_panel.stop()
            return
        if not self.queue.running and not self.queue.pending:
            self.queue_panel.show_state("Averaging the groups…", None)
            return
        partly = sum((self.queue.percent(r) or 0) / 100 for r in self.queue.running)
        fraction = (summary.done + partly) / max(1, summary.total)
        self.queue_panel.show_state(
            f"Processing runs: {summary.done} of {summary.total} done, "
            f"{len(self.queue.running)} running",
            fraction,
        )

    def _queue_drained(self, summary: Summary) -> None:
        self.queue_panel.stop()
        if summary.averaged:
            self.compare_model.changed.emit()
        reported = self.model.failures_reported
        lines = [f"{r}: {why}" for r, why in summary.failed.items() if r not in reported]
        lines += [
            f"{r}: processed, but not accepted: {why}"
            for r, why in summary.not_accepted.items()
            if r not in reported
        ]
        reported.clear()
        if summary.total <= 1 and not summary.groups and not lines:
            return
        self.say(summary.text(), 20000)
        if lines:
            if summary.not_averaged:
                lines += [f"{g} not averaged: {why}" for g, why in summary.not_averaged.items()]
            self.show_failures(lines)

    def ask_unapplied_changes(self, run_id: str, changes: list[str]) -> str | None:
        """The open run has changes not applied: ``"apply"``, ``"discard"`` or None (stay)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Changes not applied")
        box.setText(f"{run_id} has changes not applied: {'; '.join(changes)}.")
        box.setInformativeText(
            "Apply saves them and processes the run in the background while you look at "
            "the other run."
        )
        apply = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(apply)
        box.exec()
        clicked = box.clickedButton()
        if clicked is apply:
            return "apply"
        if clicked is discard:
            return "discard"
        return None

    def ask_discard(self, changes: list[str]) -> bool:
        """Drop several changes not applied? True to drop them."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Discard changes")
        box.setText(f"Discard {len(changes)} changes not applied?")
        box.setInformativeText("; ".join(changes).capitalize() + ". This cannot be undone.")
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton("Keep them", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is discard

    def ask_quit_with_changes(self, run_id: str, changes: list[str]) -> bool:
        """The open run has changes not applied: quit anyway? True to quit."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Changes not applied")
        box.setText(f"{run_id} has changes not applied: {'; '.join(changes)}.")
        box.setInformativeText(
            "They are lost when the window closes. To keep them, go back and press Apply."
        )
        quit_button = box.addButton("Quit without applying", QMessageBox.ButtonRole.DestructiveRole)
        back = box.addButton("Go back", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(back)
        box.exec()
        return box.clickedButton() is quit_button

    def ask_runs_folder(self, title: str) -> Path | None:
        """A folder to search for runs, or None."""
        recent = self.model.session.settings.recent()
        start = str(recent[0].parent) if recent else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, title, start)
        return Path(folder) if folder else None

    def ask_runs_to_add(self, found: Scan) -> list[Found] | None:
        """Which of the bundles found to add, or None."""
        project = self.model.session.project
        dialog = AddRunsDialog(found, project.name if project else "the project", self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.chosen()

    def ask_process_many(self, count: int, jobs: int, seconds: float | None) -> int | None:
        """Process ``count`` runs? Returns how many at a time, or None to cancel.

        ``seconds`` is the time of a first processing one at a time.
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("Process runs")
        spin = QSpinBox()
        spin.setRange(1, 16)
        spin.setValue(jobs)
        spin.setToolTip("Results do not depend on it; more at a time needs more memory")
        estimate = QLabel()
        estimate.setWordWrap(True)

        def say() -> None:
            if seconds is None:
                estimate.setText("")
                return
            minutes = max(1, round(seconds / spin.value() / 60))
            estimate.setText(
                f"Up to about {minutes} min. Results that can be reused (the same inputs "
                "processed before) are faster."
            )

        spin.valueChanged.connect(lambda _v: say())
        say()
        form = QFormLayout(dialog)
        form.addRow(QLabel(f"Process {count} runs in the background?"))
        form.addRow("Runs at a time", spin)
        form.addRow(estimate)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Process")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return spin.value()

    def ask_find_missing(self, run_id: str, path: str, state: str) -> bool:
        """The run's bundle is not where the project saw it: look for it?"""
        what = "is not" if state == "missing" else "is not the copy the project saw"
        return ask(
            self,
            "Run folder not found",
            f"The run folder of {run_id} {what} at\n{path}",
            "Find run folder…",
            "Not now",
            detail="Find run folder searches a folder you choose for this run and records where "
            "it is now.",
        )

    def ask_which_project(self) -> tuple[str, Path] | None:
        """Where results go: ``("open", folder)``, ``("create", folder)`` or None.

        Offers the most recent project first; with none, asks for a new folder.
        """
        recent = self.model.session.settings.recent_projects()
        if not recent:
            folder = self.ask_project_folder()
            return None if folder is None else ("create", folder)
        last = recent[0]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Which project?")
        box.setText(
            "Results are kept in a project folder, never in the run's folder. Use the project you "
            f"used last?\n\n{last.name}\n{last}"
        )
        use = box.addButton(f"Use {last.name}", QMessageBox.ButtonRole.AcceptRole)
        other = box.addButton("Open another…", QMessageBox.ButtonRole.ActionRole)
        new = box.addButton("New project…", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(use)
        box.exec()
        clicked = box.clickedButton()
        if clicked is use:
            return ("open", last)
        if clicked is other:
            folder = self.ask_existing_project()
            return None if folder is None else ("open", folder)
        if clicked is new:
            folder = self.ask_new_project_folder()
            return None if folder is None else ("create", folder)
        return None

    def ask_project_folder(self) -> Path | None:
        """A new folder for the first project, or None: where results should go."""
        return self._ask_project_folder(
            "Where should results go?",
            "Results are kept in a project folder of your own, never in the run's folder. A "
            "project holds as many runs as you like; File, Open recent project opens it again.",
        )

    def ask_new_project_folder(self) -> Path | None:
        """Name a new project folder, or None."""
        return self._ask_project_folder(
            "New project",
            "A project is a folder where results go: processing, averages and exports.",
        )

    def _ask_project_folder(self, title: str, explanation: str) -> Path | None:
        recent = self.model.session.settings.recent_projects()
        place = recent[0].parent if recent else Path.home()
        return ask_new_folder(
            self, title, explanation, "capa-analysis", place, "Create project folder"
        )

    def ask_existing_project(self) -> Path | None:
        """Pick an existing project folder, or None."""
        recent = self.model.session.settings.recent_projects()
        start = recent[0].parent if recent else Path.home()
        folder = QFileDialog.getExistingDirectory(self, "Open a project folder", str(start))
        return Path(folder) if folder else None

    def ask_quit_while_running(self, title: str) -> bool:
        """A job is running: quit anyway (and cancel it)?"""
        return ask(
            self,
            "A job is running",
            f"{title} is still running.",
            "Quit and cancel",
            "Keep running",
            detail="Quitting cancels it, and nothing from it is saved.",
            warning=True,
        )

    def say(self, text: str, ms: int = 10000) -> None:
        """A passing message in the status bar, also kept in View, Messages."""
        self.statusBar().showMessage(text, ms)
        LOG.add(text)

    def show_messages(self) -> None:
        """Every message of the session, newest last."""
        lines = [m.line() for m in LOG.messages] or ["No messages yet."]
        ListDialog(
            "Messages",
            "What the app has said this session, errors marked ⚠.",
            lines,
            self,
        ).exec()

    def show_error(self, title: str, message: str) -> None:
        """Tell the user something went wrong."""
        LOG.add(f"{title}: {message}", "error")
        QMessageBox.warning(self, title, message)

    def show_failures(self, lines: list[str]) -> None:
        """Several runs were not processed: one row each, in a list that scrolls."""
        n = sum(1 for line in lines if " not averaged: " not in line)
        ListDialog(
            "Some runs were not processed",
            f"{n} run{'s' if n != 1 else ''} were not processed or not accepted. Each line says "
            "why; Copy puts them on the clipboard.",
            lines,
            self,
        ).exec()

    # Jobs

    def _job_ended(self, state: str, message: str) -> None:
        self.jobs.stop()
        self.say(message, 10000)
        if state == "failed":
            self.show_error("Processing failed", message)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            f"About {APP_TITLE}",
            f"{APP_TITLE} {short_version()}\n\nAnalysis of CAPA run bundles.\n\n"
            f"Full version: {__version__}\nLog file: {log_file()}",
        )

    # Help

    def _unit_changed(self) -> None:
        self.unit_actions[TEMPERATURE.kelvin].setChecked(True)

    def _go_to_tab(self, index: int) -> None:
        if self.tabs.isTabEnabled(index):
            self.pages.setCurrentWidget(self.main_page)
            self.tabs.setCurrentIndex(index)

    def show_shortcuts(self) -> None:
        """List every keyboard shortcut."""
        rows = "".join(
            f"<tr><td><b>{keys}</b></td><td>{what}</td></tr>" for keys, what in SHORTCUTS
        )
        QMessageBox.information(
            self, "Keyboard shortcuts", f"<table cellspacing='6'>{rows}</table>"
        )

    def open_link(self, url: str) -> None:
        """Open a web page in the browser, or say where it is when none opens."""
        if not links.open_link(url):
            self.show_error("No browser opened", f"Open this address in a browser:\n{url}")

    def diagnostics(self) -> str:
        """The text a problem report needs (what ``capa-analyze doctor`` prints)."""
        return diagnostics.report_text(diagnostics.report(log_file()))

    def copy_diagnostics(self) -> None:
        """Put the diagnostics on the clipboard."""
        QGuiApplication.clipboard().setText(self.diagnostics())
        self.say("Diagnostics copied. Paste them into your problem report.", 10000)

    def report_problem(self) -> None:
        """Say who to tell and what to include, with buttons to copy and to open the page."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Report a problem")
        box.setText(
            "Tell whoever looks after CAPA Analyzer in your lab, or open an issue on the "
            "project's page."
        )
        box.setInformativeText(
            "Include the run id, what you did and what happened, and the diagnostics "
            f"(Copy diagnostics puts them on the clipboard). The log file may help too:\n"
            f"{log_file()}"
        )
        copy = box.addButton("Copy diagnostics", QMessageBox.ButtonRole.ActionRole)
        page = box.addButton("Open the issue page", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is copy:
            self.copy_diagnostics()
        elif box.clickedButton() is page:
            self.open_link(links.issues())

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ask first when changes are not applied or a job runs, then stop background
        work and close."""
        run = self.model.session.run
        changes = self.model.changes.describe()
        if run is not None and changes and not self.ask_quit_with_changes(run.run_id, changes):
            event.ignore()
            return
        job = self.model.job
        waiting = len(self.queue.running) + len(self.queue.pending)
        if job is not None and not job.done:
            title = job.spec.title
        elif self.queue.busy:
            title = f"Processing {waiting} run{'s' if waiting != 1 else ''}"
        elif self.export_model.busy:
            title = "The export"
        else:
            title = None
        if title is not None and not self.ask_quit_while_running(title):
            event.ignore()
            return
        self.export_model.cancel()
        self.save_layout()
        self.model.close()
        super().closeEvent(event)

    # What the window remembers between sessions

    def layout_file(self) -> Path:
        """Where the window's size, dividers and choices are kept between sessions."""
        return self.model.session.settings.data_dir / "window.ini"

    def _workspaces(self) -> dict[str, QWidget]:
        return {
            "review": self.review,
            "channels": self.channels,
            "mass": self.mass,
            "ir": self.ir,
            "video": self.video,
            "compare": self.compare,
            "export": self.exports,
            "specimens": self.specimens,
            "instruments": self.instruments,
        }

    def _workspace(self, name: str) -> QWidget | None:
        return self._workspaces().get(name)

    def save_layout(self) -> None:
        """Keep the window's size and place, the dividers, the tab in view, the plot marks
        shown and the temperature unit, for next time."""
        store = QSettings(str(self.layout_file()), QSettings.Format.IniFormat)
        store.setValue("window/geometry", self.saveGeometry())
        store.setValue("window/state", self.saveState())
        current = self.tabs.currentWidget()
        for name, widget in self._workspaces().items():
            if widget is current:
                store.setValue("window/tab", name)
            for splitter in widget.findChildren(QSplitter):
                key = splitter.objectName()
                if key:
                    store.setValue(f"splitters/{name}/{key}", splitter.saveState())
        for name, actions in (
            ("review", self.review.plots.layer_actions),
            ("mass", self.mass.layer_actions),
        ):
            for key, action in actions.items():
                store.setValue(f"marks/{name}/{key}", action.isChecked())
        store.setValue("units/kelvin", TEMPERATURE.kelvin)
        store.sync()

    def restore_layout(self) -> None:
        """Put back what :meth:`save_layout` kept; anything missing keeps its default."""
        path = self.layout_file()
        if not path.is_file():
            return
        store = QSettings(str(path), QSettings.Format.IniFormat)
        geometry = store.value("window/geometry")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        state = store.value("window/state")
        if isinstance(state, QByteArray):
            self.restoreState(state)
        tab = store.value("window/tab")
        self._saved_tab = tab if isinstance(tab, str) else None
        for name, widget in self._workspaces().items():
            for splitter in widget.findChildren(QSplitter):
                key = splitter.objectName()
                if not key:
                    continue
                saved = store.value(f"splitters/{name}/{key}")
                if isinstance(saved, QByteArray):
                    _restore_splitter(splitter, saved)
        for name, actions in (
            ("review", self.review.plots.layer_actions),
            ("mass", self.mass.layer_actions),
        ):
            for key, action in actions.items():
                shown = store.value(f"marks/{name}/{key}")
                if shown is not None:
                    action.setChecked(str(shown).lower() == "true")
        kelvin = store.value("units/kelvin")
        if kelvin is not None:
            TEMPERATURE.set_kelvin(str(kelvin).lower() == "true")  # Channels follows it


def _restore_splitter(splitter: QSplitter, saved: QByteArray) -> None:
    """Restore a splitter's dividers without letting a saved state flip its orientation."""
    orientation = splitter.orientation()
    before = splitter.saveState()
    if not splitter.restoreState(saved) or splitter.orientation() != orientation:
        splitter.restoreState(before)
