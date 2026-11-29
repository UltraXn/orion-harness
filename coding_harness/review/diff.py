"""Parseo de `git diff` unificado en archivos y hunks con numeración de líneas vieja y nueva.

Maneja archivos nuevos y borrados, renombres, binarios, CRLF, `\\ No newline at end of file` y nombres con
espacios o entre comillas (escapes de C, incluidos octales UTF-8). También acepta diffs unificados sin la
cabecera `diff --git` (solo `---`/`+++`), como el `suggestion` de un comentario.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


@dataclass
class DiffLine:
    kind: str  # " " contexto, "+" añadida, "-" borrada
    text: str
    old_no: int | None
    new_no: int | None


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""
    lines: list[DiffLine] = field(default_factory=list)

    def new_span(self) -> tuple[int, int]:
        """Rango de líneas nuevas que cubre el hunk. Un borrado puro toca las dos líneas que lo rodean."""
        if self.new_count:
            return self.new_start, self.new_start + self.new_count - 1
        return max(self.new_start, 1), self.new_start + 1

    def added_lines(self) -> set[int]:
        return {ln.new_no for ln in self.lines if ln.kind == "+"}


@dataclass
class FileDiff:
    old_path: str | None  # None si el archivo es nuevo
    new_path: str | None  # None si el archivo fue borrado
    status: str = "modified"  # added | deleted | modified | renamed
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""


def _unquote(name: str) -> str:
    """Quita las comillas de C que pone git (`"a/caf\\303\\251.py"`) y decodifica los bytes UTF-8."""
    if not (len(name) >= 2 and name[0] == '"' and name[-1] == '"'):
        return name
    body, out, i = name[1:-1], bytearray(), 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567":
                octal = re.match(r"[0-7]{1,3}", body[i + 1 :]).group()
                out.append(int(octal, 8))
                i += 1 + len(octal)
                continue
            out.append(_C_ESCAPES.get(nxt, ord(nxt)))
            i += 2
            continue
        out.extend(ch.encode("utf-8"))
        i += 1
    return out.decode("utf-8", errors="replace")


def _header_path(raw: str) -> str | None:
    """Ruta de una línea `---`/`+++`: sin el tab final de git, sin comillas, sin prefijo a/ o b/."""
    raw = raw.rstrip("\t")
    if raw == "/dev/null":
        return None
    path = _unquote(raw)
    return path[2:] if path[:2] in ("a/", "b/") else path


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Separa `a/<viejo> b/<nuevo>` de la línea `diff --git`. Solo se usa si no hay `---`/`+++` ni `rename`."""
    quoted = re.match(r'"(?:[^"\\]|\\.)*"', rest)
    if quoted:
        return _header_path(quoted.group()), _header_path(rest[quoted.end() + 1 :])
    if ' "' in rest:
        old, new = rest.split(' "', 1)
        return _header_path(old), _header_path('"' + new)
    half = (len(rest) - 1) // 2  # mismo nombre a ambos lados: git lo parte por la mitad
    if len(rest) % 2 == 1 and rest[half] == " " and rest[2:half] == rest[half + 3 :]:
        return _header_path(rest[:half]), _header_path(rest[half + 1 :])
    old, sep, new = rest.partition(" b/")
    return _header_path(old), (_header_path("b/" + new) if sep else None)


def is_unified_diff(text: str) -> bool:
    """True si el texto parece un diff unificado (como el `suggestion` del §5) y no código suelto."""
    return text.lstrip().startswith(("--- ", "diff --git", "@@ "))


def parse_diff(text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    current: FileDiff | None = None
    hunk: Hunk | None = None
    old_left = new_left = 0
    old_no = new_no = 0
    seen_minus = False  # el archivo actual ya tuvo su línea `---`

    for line in text.split("\n"):
        line = line[:-1] if line.endswith("\r") else line

        if hunk is not None and (old_left > 0 or new_left > 0):
            kind, body = line[:1], line[1:]
            if kind == "\\":  # "\ No newline at end of file": no es una línea del archivo
                continue
            if kind == " " or line == "":
                hunk.lines.append(DiffLine(" ", body, old_no, new_no))
                old_no, new_no, old_left, new_left = old_no + 1, new_no + 1, old_left - 1, new_left - 1
                continue
            if kind == "-":
                hunk.lines.append(DiffLine("-", body, old_no, None))
                old_no, old_left = old_no + 1, old_left - 1
                continue
            if kind == "+":
                hunk.lines.append(DiffLine("+", body, None, new_no))
                new_no, new_left = new_no + 1, new_left - 1
                continue
            hunk = None  # hunk truncado: la línea se interpreta como cabecera

        if line.startswith("diff --git "):
            old, new = _split_git_header(line[len("diff --git ") :])
            current, hunk, seen_minus = FileDiff(old, new), None, False
            files.append(current)
        elif line.startswith("--- ") and (current is None or current.hunks or seen_minus):
            current, hunk, seen_minus = FileDiff(_header_path(line[4:]), None), None, True
            files.append(current)
        elif current is None:
            continue
        elif line.startswith("--- "):
            current.old_path, seen_minus = _header_path(line[4:]), True
        elif line.startswith("+++ "):
            current.new_path = _header_path(line[4:])
        elif line.startswith("rename from "):
            current.old_path, current.status = _unquote(line[len("rename from ") :]), "renamed"
        elif line.startswith("rename to "):
            current.new_path, current.status = _unquote(line[len("rename to ") :]), "renamed"
        elif line.startswith("new file mode"):
            current.status = "added"
        elif line.startswith("deleted file mode"):
            current.status = "deleted"
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            current.is_binary = True
        elif (m := _HUNK_RE.match(line)) is not None:
            old_start, new_start = int(m.group(1)), int(m.group(3))
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            hunk = Hunk(old_start, old_left, new_start, new_left, m.group(5).strip())
            current.hunks.append(hunk)
            old_no, new_no = old_start, new_start

    for f in files:
        if f.status == "added" or (f.old_path is None and f.status == "modified"):
            f.old_path, f.status = None, "added"
        elif f.status == "deleted" or (f.new_path is None and f.status == "modified"):
            f.new_path, f.status = None, "deleted"
    return files
