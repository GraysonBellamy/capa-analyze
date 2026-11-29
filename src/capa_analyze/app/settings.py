"""Per-user folders and small preferences.

Where the frame-index cache goes when no project is open, which bundle folders
and which projects the user opened last. Kept in the user's own data and cache
folders, never beside a bundle.
"""

from __future__ import annotations

import getpass
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import platformdirs

APP_NAME = "capa-analyze"
MAX_RECENT = 10


def user_name() -> str:
    """The login name, used as the author of a decision."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"


def _full(path: Path | str) -> Path:
    """An absolute path; a relative one is taken from the current folder."""
    return Path(path).expanduser().absolute()


@dataclass
class Settings:
    """User folders and preferences.

    Attributes:
        data_dir: Where preferences are stored.
        cache_dir: Disposable cache used when no project is open.
    """

    data_dir: Path = field(default_factory=lambda: Path(platformdirs.user_data_dir(APP_NAME)))
    cache_dir: Path = field(default_factory=lambda: Path(platformdirs.user_cache_dir(APP_NAME)))

    @property
    def _prefs_file(self) -> Path:
        return self.data_dir / "preferences.json"

    def _prefs(self) -> dict[str, object]:
        try:
            raw = json.loads(self._prefs_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def specimen_database(self) -> Path | None:
        """The specimen database this user works with by default, or None."""
        value = self._prefs().get("specimen_database")
        return Path(value) if isinstance(value, str) and value else None

    def set_specimen_database(self, path: Path | None) -> None:
        """Remember (or forget, with None) the default specimen database.

        The full path is kept, so the default works from any folder.
        """
        prefs = self._prefs()
        prefs["specimen_database"] = None if path is None else str(_full(path))
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._prefs_file.write_text(json.dumps(prefs, indent=2))
        except OSError:
            pass  # a preference that cannot be saved is not worth stopping for

    def length_unit(self) -> str:
        """The unit last used to type a diameter or thickness: ``mm`` or ``in``."""
        return "in" if self._prefs().get("length_unit") == "in" else "mm"

    def set_length_unit(self, unit: str) -> None:
        """Remember the unit diameters and thicknesses are typed in."""
        prefs = self._prefs()
        prefs["length_unit"] = unit
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._prefs_file.write_text(json.dumps(prefs, indent=2))
        except OSError:
            pass  # a preference that cannot be saved is not worth stopping for

    def ir_threads(self) -> int:
        """Threads an IR job uses (frame pass and Monte Carlo); results do not depend on it.

        The preference ``ir_threads``; by default half the processors, at most 4.
        """
        value = self._prefs().get("ir_threads")
        if isinstance(value, int) and value > 0:
            return value
        return max(1, min(4, (os.cpu_count() or 2) // 2))

    def process_jobs(self) -> int:
        """Runs processed at once when many are processed; results do not depend on it.

        The preference ``process_jobs``; by default as many as use half the
        processors with :meth:`ir_threads` each (2 on 16 or more, 1 below).
        """
        value = self._prefs().get("process_jobs")
        if isinstance(value, int) and value > 0:
            return value
        return max(1, (os.cpu_count() or 2) // (2 * self.ir_threads()))

    def set_process_jobs(self, value: int) -> None:
        """Remember how many runs to process at once."""
        prefs = self._prefs()
        prefs["process_jobs"] = max(1, int(value))
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._prefs_file.write_text(json.dumps(prefs, indent=2))
        except OSError:
            pass  # a preference that cannot be saved is not worth stopping for

    def export_choice(self, kind: str) -> dict[str, list[str]] | None:
        """The data, formats and items last exported for a run or a group, or None."""
        value = self._prefs().get("export", {})
        chosen = value.get(kind) if isinstance(value, dict) else None
        if not isinstance(chosen, dict):
            return None
        out: dict[str, list[str]] = {}
        for key in ("data", "formats", "also"):
            names = chosen.get(key)
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                return None
            out[key] = list(names)
        return out

    def set_export_choice(
        self, kind: str, data: list[str], formats: list[str], also: list[str]
    ) -> None:
        """Remember what was last exported for a run or a group."""
        prefs = self._prefs()
        choices = prefs.get("export")
        choices = dict(choices) if isinstance(choices, dict) else {}
        choices[kind] = {"data": data, "formats": formats, "also": also}
        prefs["export"] = choices
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._prefs_file.write_text(json.dumps(prefs, indent=2))
        except OSError:
            pass  # a preference that cannot be saved is not worth stopping for

    @property
    def _recent_file(self) -> Path:
        return self.data_dir / "recent.json"

    @property
    def _recent_projects_file(self) -> Path:
        return self.data_dir / "recent_projects.json"

    @staticmethod
    def _read_list(path: Path) -> list[Path]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        return [Path(p) for p in raw if isinstance(p, str) and Path(p).exists()]

    def _put_first(self, path: Path, folder: Path, current: list[Path]) -> None:
        entries = [str(folder)] + [str(p) for p in current if p != folder]
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(entries[:MAX_RECENT], indent=2))
        except OSError:
            pass  # a preference that cannot be saved is not worth stopping for

    def recent(self) -> list[Path]:
        """Bundle folders opened recently, newest first, that still exist."""
        return self._read_list(self._recent_file)

    def remember(self, folder: Path) -> None:
        """Put a bundle folder at the top of the recent list."""
        self._put_first(self._recent_file, folder, self.recent())

    def recent_projects(self) -> list[Path]:
        """Projects opened or created recently, newest first, that still exist."""
        return [p for p in self._read_list(self._recent_projects_file) if p.is_dir()]

    def remember_project(self, folder: Path) -> None:
        """Put a project at the top of the recent projects."""
        self._put_first(self._recent_projects_file, folder, self.recent_projects())
