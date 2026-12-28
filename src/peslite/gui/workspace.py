"""Read sources and results within the selected workspace."""

from __future__ import annotations

import base64
import csv
import functools
import hashlib
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator

from ..assembly.addons import PROJECT_ADDONS, project_directory
from ..cli import CASE_SUFFIXES
from ..defaults import DEFAULT_OUTPUT_DIRECTORY

MODEL_SUFFIXES = frozenset(CASE_SUFFIXES)
READ_SUFFIXES = MODEL_SUFFIXES | {".pesdbg", ".yaml", ".yml", ".json", ".csv"}
MAX_FILE_SIZE = 4 * 1024 * 1024
# A download, one file or the files of a directory as a ZIP archive.
MAX_DOWNLOAD = 16 * MAX_FILE_SIZE
MAX_ROWS = 4000
MAX_SCANNED_ROWS = 20000
MAX_CSV_RECORD_BYTES = 1024 * 1024
# What a file or directory name cannot hold on some file system, in an archive or a download.
_UNPORTABLE = re.compile(r'[\x00-\x1f\x7f<>:"|?*\\]|[ .]$')


def is_addon(name: str) -> bool:
    """A Python addon of a project: a .py file inside a PESaddons directory, outside the results.
    It can be listed and read like a source and still runs only after explicit trust."""
    path = PurePosixPath(name)
    return (path.suffix.lower() == ".py" and PROJECT_ADDONS in path.parts[:-1]
            and path.parts[0] != DEFAULT_OUTPUT_DIRECTORY)


def _mark(handle: BinaryIO, offset: int) -> str:
    """A digest of the bytes just before a cursor: a file that was started over has another."""
    start = max(0, offset - 64)
    handle.seek(start)
    return hashlib.sha256(handle.read(offset - start)).hexdigest()[:16]


class WorkspaceError(ValueError):
    """A rejected client operation; HTTP adapters use its status code."""

    status = 400


class FileConflict(WorkspaceError):
    """A streamed result was replaced or truncated."""

    status = 409


def _reported(operation):
    """Report a file operation that the system refuses by its workspace path."""
    @functools.wraps(operation)
    def checked(self, name="", *arguments, **options):
        try:
            return operation(self, name, *arguments, **options)
        except OSError as exc:
            raise WorkspaceError(f"{name or 'workspace'}: {exc.strerror or 'not accessible'}") from exc
    return checked


class Workspace:
    """Directory-scoped, symlink-free access to source, addon and result files."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise WorkspaceError("workspace root must be a directory")

    def path(self, name: str, *, suffixes: frozenset[str] | set[str] | None = READ_SUFFIXES,
             directory: bool = False) -> Path:
        if directory and name == "":
            return self.root
        if not isinstance(name, str) or not name:
            raise WorkspaceError("a workspace-relative POSIX path is required")
        relative = PurePosixPath(name)
        if relative.is_absolute() or any(part.startswith(".") for part in relative.parts):
            raise WorkspaceError("absolute, hidden or parent-directory paths are forbidden")
        if any(_UNPORTABLE.search(part) for part in relative.parts):
            raise WorkspaceError('names cannot hold control characters or any of <>:"|?*\\, '
                                 "or end in a space or a dot")
        candidate = self.root.joinpath(*relative.parts)
        # Reject links at every ancestor, including dangling links.  Resolving a
        # link within the root is also forbidden to avoid read/write aliasing.
        for segment in (candidate, *candidate.parents):
            if segment == self.root:
                break
            if segment.is_symlink():
                raise WorkspaceError("symlink paths are not allowed")
            if segment != candidate and segment.is_file():
                raise WorkspaceError(f"{segment.relative_to(self.root).as_posix()} is a file, "
                                     "not a directory")
        if not candidate.resolve().is_relative_to(self.root):
            raise WorkspaceError("path escapes the workspace")
        if suffixes is not None and candidate.suffix.lower() not in suffixes:
            raise WorkspaceError("unsupported file type")
        return candidate

    def handled(self, path: Path) -> bool:
        """Whether the page lists and reads a file: a source, a result or an addon."""
        return (path.suffix.lower() in READ_SUFFIXES
                or is_addon(path.relative_to(self.root).as_posix()))

    def file(self, name: str) -> Path:
        """The path of a file that the page handles."""
        path = self.path(name, suffixes=None)
        if not self.handled(path):
            raise WorkspaceError(f"expected a file ending in {', '.join(sorted(READ_SUFFIXES))} "
                                 f"or a .py file inside a {PROJECT_ADDONS} directory")
        return path

    def shown(self, path: Path) -> bool:
        """Whether the page shows a directory entry: no hidden entry and no link, and of the
        files those it handles."""
        return (not path.name.startswith(".") and not path.is_symlink()
                and (self.handled(path) or path.is_dir()))

    @_reported
    def tree(self, directory: str = "") -> list[dict[str, Any]]:
        path = self.path(directory, suffixes=None, directory=True)
        if not path.is_dir():
            raise WorkspaceError("directory does not exist")
        return [{"name": child.name, "path": child.relative_to(self.root).as_posix(),
                 "directory": child.is_dir()}
                for child in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                if self.shown(child)]

    def walk(self, base: Path) -> Iterator[Path]:
        """The files under a directory that the page shows, each once."""
        for directory, names, files in os.walk(base):
            names[:] = sorted(item for item in names if self.shown(Path(directory, item)))
            yield from (path for path in (Path(directory, item) for item in sorted(files))
                        if self.shown(path))

    @_reported
    def read(self, name: str) -> dict[str, str]:
        """A handled file's text, with a digest for detecting external changes."""
        path = self.file(name)
        if not path.is_file() or path.stat().st_size > MAX_FILE_SIZE:
            raise WorkspaceError(f"{name} is not a file of at most 4 MiB")
        data = path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{name} is not UTF-8") from exc
        return {"path": name, "text": text, "version": hashlib.sha256(data).hexdigest()}

    @_reported
    def csv(self, name: str, *, offset: int = 0, limit: int = 1000, stride: int = 1,
            byte_offset: int | None = None, mark: str | None = None) -> dict[str, Any]:
        """Read at most MAX_SCANNED_ROWS records from a numeric CSV stream.

        A byte cursor avoids rescanning millions of rows during live tailing; the mark that
        came with it tells a file that was started over, even one as long as before.
        The row-based offset is retained for existing clients. No incomplete
        record is consumed, so a growing simulator output can be read later.
        """
        path = self.path(name, suffixes={".csv"})
        if not path.is_file():
            raise WorkspaceError("CSV does not exist")
        if (offset < 0 or not 1 <= limit <= MAX_ROWS or not 1 <= stride <= 10000 or
                byte_offset is not None and byte_offset < 0):
            raise WorkspaceError("invalid CSV window")
        with path.open("rb") as handle:
            header = handle.readline(MAX_CSV_RECORD_BYTES + 1)
            if not header:
                return {"columns": [], "rows": [], "nextOffset": 0,
                        "nextByteOffset": 0, "mark": _mark(handle, 0), "eof": True}
            if len(header) > MAX_CSV_RECORD_BYTES or not header.endswith(b"\n"):
                raise WorkspaceError("CSV header exceeds the record limit or is incomplete")
            columns = next(csv.reader([header.decode("utf-8-sig")]))
            if not columns or any(not key for key in columns) or len(set(columns)) != len(columns):
                raise WorkspaceError("CSV header contains empty or duplicated column names")
            first_row = handle.tell()
            index = offset
            if byte_offset is not None:
                if (byte_offset < first_row or byte_offset > path.stat().st_size
                        or mark is not None and mark != _mark(handle, byte_offset)):
                    raise FileConflict("CSV changed or truncated; restart reading from the beginning")
                handle.seek(byte_offset)
            else:
                index = 0
                for _ in range(offset):
                    record = handle.readline(MAX_CSV_RECORD_BYTES + 1)
                    if not record or not record.endswith(b"\n"):
                        break
                    index += 1

            rows: list[list[Any]] = []
            scanned = 0
            eof = False
            while scanned < MAX_SCANNED_ROWS and len(rows) < limit:
                beginning = handle.tell()
                record = handle.readline(MAX_CSV_RECORD_BYTES + 1)
                if not record:
                    eof = True
                    break
                if len(record) > MAX_CSV_RECORD_BYTES:
                    raise WorkspaceError("CSV record exceeds 1 MiB")
                if not record.endswith(b"\n"):
                    # In-progress writer; do not consume a partial final line.
                    handle.seek(beginning)
                    eof = True
                    break
                scanned += 1
                try:
                    cells = next(csv.reader([record.decode("utf-8")]))
                except (UnicodeDecodeError, csv.Error) as exc:
                    raise WorkspaceError(f"invalid CSV row: {exc}") from exc
                if len(cells) == len(columns) and index % stride == 0:
                    values: list[Any] = []
                    for cell in cells:
                        if not cell.strip():
                            values.append(None)
                        else:
                            try:
                                number = float(cell)
                                values.append(number if math.isfinite(number) else None)
                            except ValueError:
                                values.append(cell)
                    rows.append(values)
                index += 1
            position = handle.tell()
            if position >= path.stat().st_size:
                eof = True
            return {"columns": columns, "rows": rows, "nextOffset": index,
                    "nextByteOffset": position, "mark": _mark(handle, position), "eof": eof}

    def summary(self, name: str) -> dict:
        path = self.path(name, suffixes={".json"})
        if path.name != "summary.json":
            raise WorkspaceError("only summary.json can be shown as a simulation summary")
        data = json.loads(self.read(name)["text"])
        model = path.with_name("simulation.pes")
        return {"summary": data,
                "simulationFile": model.relative_to(self.root).as_posix()
                if model.is_file() and not model.is_symlink() else None}

    def json_document(self, name: str) -> dict[str, Any]:
        """Read any workspace JSON file through the same bounded path."""
        return {"document": json.loads(self.read(name)["text"])}

    @_reported
    def download(self, name: str) -> str:
        """A file's bytes, base64-encoded, for download."""
        path = self.file(name)
        if not path.is_file() or path.stat().st_size > MAX_DOWNLOAD:
            raise WorkspaceError("file not found or larger than 64 MiB")
        return base64.b64encode(path.read_bytes()).decode("ascii")

    @_reported
    def zip(self, name: str) -> str:
        """A directory (or one file) as a base64 ZIP archive, for download."""
        source = self.path(name, suffixes=None, directory=True)
        if not source.exists():
            raise WorkspaceError("file or directory does not exist")
        paths = list(self.walk(source)) if source.is_dir() else [self.file(name)]
        if not paths:
            raise WorkspaceError("nothing to download")
        if sum(path.stat().st_size for path in paths) > MAX_DOWNLOAD:
            raise WorkspaceError("more than 64 MiB to download; download a folder inside it")
        base = source.parent if name else source
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
            for path in paths:
                archive.write(path, path.relative_to(base).as_posix())
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def has_project_addons(self, name: str) -> bool:
        """Whether a run of a simulation file imports project addons."""
        return project_directory(self.path(name, suffixes=MODEL_SUFFIXES)).is_dir()
