"""A small dialog to make a new folder: a name, where it goes, and Create.

Used for a new project and a new specimen database, instead of a save-file
dialog (which asks for a file). The name and the place are filled in with a
suggestion, and the full path is shown before anything is made.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from capa_analyze.gui import colours


class NewFolderDialog(QDialog):
    """Name a new folder and choose where it goes.

    Args:
        title: The window title, a question ("Where should results go?").
        explanation: One or two sentences on what the folder is for.
        name: The suggested folder name.
        place: The suggested folder to put it in.
        create_text: The Create button's text ("Create project folder").
    """

    def __init__(
        self,
        title: str,
        explanation: str,
        name: str,
        place: Path,
        create_text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        intro = QLabel(explanation)
        intro.setWordWrap(True)
        self.name = QLineEdit(name)
        self.place = QLineEdit(str(place))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        where = QHBoxLayout()
        where.addWidget(self.place, 1)
        where.addWidget(browse)
        self.full = QLabel("")
        self.full.setWordWrap(True)
        self.error = QLabel("")
        self.error.setStyleSheet(colours.error_style())
        self.error.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("In", where)
        form.addRow("", self.full)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.create_button = buttons.addButton(create_text, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.name.textChanged.connect(self._check)
        self.place.textChanged.connect(self._check)
        self._check()

    def folder(self) -> Path:
        """The folder the fields name."""
        return Path(self.place.text().strip()).expanduser() / self.name.text().strip()

    def problem(self) -> str | None:
        """Why the folder cannot be made, or None."""
        name, place = self.name.text().strip(), self.place.text().strip()
        if not name:
            return "Type a name for the folder."
        if any(c in name for c in '/\\:*?"<>|'):
            return 'A folder name cannot hold / \\ : * ? " < > or |.'
        if not place:
            return "Choose where the folder goes."
        if not Path(place).expanduser().is_dir():
            return f"{place} is not a folder."
        folder = self.folder()
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            return f"{folder} already exists and is not empty; choose another name."
        return None

    def _check(self) -> None:
        problem = self.problem()
        self.full.setText("" if problem else f"Creates {self.folder()}")
        self.error.setText(problem or "")
        self.create_button.setEnabled(problem is None)

    def _browse(self) -> None:
        start = self.place.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Where the folder goes", start)
        if chosen:
            self.place.setText(chosen)

    def accept(self) -> None:
        """Close only when the folder can be made."""
        if self.problem() is None:
            super().accept()


def free_name(place: Path, base: str) -> str:
    """``base``, or ``base-2``, ``base-3``… when a non-empty folder has that name."""
    name, n = base, 1
    while (place / name).exists() and (
        not (place / name).is_dir() or any((place / name).iterdir())
    ):
        n += 1
        name = f"{base}-{n}"
    return name


def ask_new_folder(
    parent: QWidget,
    title: str,
    explanation: str,
    name: str,
    place: Path,
    create_text: str,
) -> Path | None:
    """Show the dialog; the folder chosen, or None when cancelled."""
    dialog = NewFolderDialog(title, explanation, free_name(place, name), place, create_text, parent)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.folder()


__all__ = ["NewFolderDialog", "ask_new_folder", "free_name"]
