"""Terminal banner for the OrionXn Coding Harness (ANSI TrueColor, stdlib only).

The logo is a 24x24 pixel matrix pre-rasterized from the official brand asset
``docs/brand/orionxn-app-icon.svg`` (exact area coverage,
quantized to the brand palette, no blending). Two vertical pixels share one
terminal cell via the half-block glyphs ``▀`` / ``▄``, giving 24x12 characters.

Interlace preserved from the SVG: the top-left and bottom-right blades pass
OVER the white ring (the ring is cut), the top-right and bottom-left blades
pass UNDER it (the blade is cut). ``tests/test_coding_harness_banner.py``
re-rasterizes the SVG and fails if this matrix drifts from the asset.
"""

from __future__ import annotations

import os
import re
import sys
from typing import TextIO

__all__ = ["get_banner_text", "print_banner", "strip_ansi"]

# Legend: "." transparent | "B" frame stroke #2A2A2A | "K" frame #0A0A0A
#         "W" ring #E6E6E6 | "V" blades + core #8C4AF0
LOGO_PIXELS: tuple[str, ...] = (
    "....BBBBBBBBBBBBBBBB....",
    "...BKKKKKKKKKKKKKKKKB...",
    "..BKKKKKKKKKKKKKKKKKKB..",
    ".BVVVKKKKKKKKKKKKKKVVVB.",
    "BKKVVVKKWWWWWWWWKKVVVKKB",
    "BKKKVVVKWKKKKKKWWKVVKKKB",
    "BKKKKVVVKKKKKKKKWWKKKKKB",
    "BKKKKKVVVKKKKKKVKWWKKKKB",
    "BKKKWWKVVVKKKKVVVKWWKKKB",
    "BKKKWKKKVVVKKVVVKKKWKKKB",
    "BKKKWKKKKVKKKKVKKKKWKKKB",
    "BKKKWKKKKKKVVKKKKKKWKKKB",
    "BKKKWKKKKKKVVKKKKKKWKKKB",
    "BKKKWKKKKVKKKKVKKKKWKKKB",
    "BKKKWKKKVVVKKVVVKKKWKKKB",
    "BKKKWWKVVVKKKKVVVKWWKKKB",
    "BKKKKWWKVKKKKKKVVVKKKKKB",
    "BKKKKKWWKKKKKKKKVVVKKKKB",
    "BKKKVVKWWKKKKKKWKVVVKKKB",
    "BKKVVVKKWWWWWWWWKKVVVKKB",
    ".BVVVKKKKKKKKKKKKKKVVVB.",
    "..BKKKKKKKKKKKKKKKKKKB..",
    "...BKKKKKKKKKKKKKKKKB...",
    "....BBBBBBBBBBBBBBBB....",
)

_RGB: dict[str, tuple[int, int, int]] = {
    "B": (0x2A, 0x2A, 0x2A),
    "K": (0x0A, 0x0A, 0x0A),
    "W": (0xE6, 0xE6, 0xE6),
    "V": (0x8C, 0x4A, 0xF0),
}
# "Ink" pixels are drawn as glyphs (so the monochrome variant keeps the shape);
# "paper" pixels (transparent / dark frame fill) only ever become backgrounds.
_INK = frozenset("BWV")

_WHITE = "1;38;2;230;230;230"
_VIOLET = "1;38;2;140;74;240"
_GRAY = "38;2;138;138;148"
_RULE = "38;2;42;42;42"

# Right-hand text block: one tuple of (text, SGR params) segments per line.
_TEXT_BLOCK: tuple[tuple[tuple[str, str], ...], ...] = (
    (("O R I O N X N", _WHITE), ("  //  ", _GRAY), ("CODING HARNESS", _VIOLET)),
    (("Autonomous Multi-Agent Workspace & Verification", _GRAY),),
    (("─" * 50, _RULE),),
    (
        ("Node: ", _GRAY),
        ("Local Worktree", _WHITE),
        ("   Safety: ", _GRAY),
        ("Fail-Closed", _WHITE),
        ("   Gate: ", _GRAY),
        ("Judgment Day", _VIOLET),
    ),
)
_TEXT_GAP = "   "

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI escape sequences (colors, styles, cursor codes) from text."""
    return _ANSI_RE.sub("", text)


def _fg(px: str) -> str:
    return "38;2;{};{};{}".format(*_RGB[px])


def _bg(px: str) -> str:
    return "49" if px == "." else "48;2;{};{};{}".format(*_RGB[px])


def _logo_cell(top: str, bottom: str) -> tuple[str, str]:
    """Return (glyph, SGR params) for a cell holding two vertical pixels."""
    if top in _INK and bottom in _INK:
        if top == bottom:
            return "█", _fg(top) + ";49"
        return "▀", f"{_fg(top)};{_bg(bottom)}"
    if top in _INK:
        return "▀", f"{_fg(top)};{_bg(bottom)}"
    if bottom in _INK:
        return "▄", f"{_fg(bottom)};{_bg(top)}"
    return " ", _bg(top)


def _logo_lines(use_color: bool) -> list[str]:
    lines = []
    for top_row, bottom_row in zip(LOGO_PIXELS[0::2], LOGO_PIXELS[1::2]):
        cells = [_logo_cell(t, b) for t, b in zip(top_row, bottom_row)]
        if use_color:
            lines.append("".join(f"\x1b[{sgr}m{glyph}" for glyph, sgr in cells) + "\x1b[0m")
        else:
            lines.append("".join(glyph for glyph, _ in cells))
    return lines


def _text_line(segments: tuple[tuple[str, str], ...], use_color: bool) -> str:
    if use_color:
        return "".join(f"\x1b[{sgr}m{text}\x1b[0m" for text, sgr in segments)
    return "".join(text for text, _ in segments)


def _resolve_color(use_color: bool | None, stream: TextIO | None) -> bool:
    if use_color is not None:
        return use_color
    if os.environ.get("NO_COLOR"):  # https://no-color.org: set and non-empty
        return False
    if stream is None:
        return True
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004


def _enable_windows_vt(stream: TextIO) -> bool:
    """Make the Windows console behind ``stream`` interpret ANSI escapes.

    Legacy conhost (cmd / PowerShell on Windows 10) prints escapes literally
    unless ENABLE_VIRTUAL_TERMINAL_PROCESSING is set on the output handle.
    Returns True when escapes will render (always True off Windows).
    """
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        handle = msvcrt.get_osfhandle(stream.fileno())
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        mode = wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False  # not a console (file, pipe, mintty without ConPTY)
        if mode.value & _ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING))
    except (AttributeError, OSError, ValueError):  # io.UnsupportedOperation is OSError + ValueError
        return False


def get_banner_text(*, use_color: bool | None = None) -> str:
    """Render the banner (logo + text block) as a string ending in a newline.

    ``use_color=None`` enables color unless ``NO_COLOR`` is set; this function
    has no stream, so TTY detection happens in :func:`print_banner`.
    """
    color = _resolve_color(use_color, None)
    logo = _logo_lines(color)
    first_text_row = (len(logo) - len(_TEXT_BLOCK)) // 2
    lines = []
    for row, logo_line in enumerate(logo):
        text_index = row - first_text_row
        if 0 <= text_index < len(_TEXT_BLOCK):
            logo_line += _TEXT_GAP + _text_line(_TEXT_BLOCK[text_index], color)
        lines.append(logo_line)
    return "\n".join(lines) + "\n"


def print_banner(*, file: TextIO | None = None, use_color: bool | None = None) -> None:
    """Write the banner to ``file`` (default stderr).

    ``use_color=None`` emits color only if ``NO_COLOR`` is unset, the stream
    is a TTY and (on Windows) the console accepts VT mode; otherwise it falls
    back to the monochrome variant. ``use_color=True`` always emits color.
    """
    out = file if file is not None else sys.stderr
    color = _resolve_color(use_color, out)
    if color and not _enable_windows_vt(out) and use_color is None:
        color = False
    out.write(get_banner_text(use_color=color))
    out.flush()
