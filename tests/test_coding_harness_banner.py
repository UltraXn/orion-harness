"""Unit tests for the OrionXn Coding Harness terminal banner and logo renderer."""

from __future__ import annotations

import io
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from coding_harness import banner
from coding_harness.banner import get_banner_text, print_banner, strip_ansi
from coding_harness.cli import build_parser, run_cli

BRAND_SVG = Path(__file__).resolve().parents[1] / "docs/brand/orionxn-app-icon.svg"
_SVG_NS = "{http://www.w3.org/2000/svg}"
_GRID = 24

TEXT_BLOCK = [
    "O R I O N X N  //  CODING HARNESS",
    "Autonomous Multi-Agent Workspace & Verification",
    "─" * 50,
    "Node: Local Worktree   Safety: Fail-Closed   Gate: Judgment Day",
]


# --- Reference rasterizer (exact area coverage, stdlib only) -----------------
# Every subpath in the brand SVG is convex, so per-pixel coverage is computed
# exactly by Sutherland-Hodgman clipping instead of noisy supersampling.


def _subpaths(d: str, transform=lambda p: p) -> list[list[tuple[float, float]]]:
    return [
        [transform((float(x), float(y))) for x, y in re.findall(r"(-?[\d.]+),(-?[\d.]+)", sub)]
        for sub in re.findall(r"M[^M]*", d)
    ]


def _area(poly: list[tuple[float, float]]) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])) / 2


def _clip(subject: list[tuple[float, float]], convex: list[tuple[float, float]]) -> list[tuple[float, float]]:
    sign = 1 if _area(convex) > 0 else -1
    out = subject
    for a, b in zip(convex, convex[1:] + convex[:1]):
        if not out:
            break
        inp, out = out, []

        def side(p: tuple[float, float], a=a, b=b) -> float:
            return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))

        for p, q in zip(inp, inp[1:] + inp[:1]):
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _cover(*polys: list[tuple[float, float]]) -> float:
    acc = polys[0]
    for convex in polys[1:]:
        acc = _clip(acc, convex)
    return abs(_area(acc)) if len(acc) >= 3 else 0.0


def _rasterize_brand_svg() -> list[str]:
    """Rasterize orionxn-app-icon.svg to a 24x24 palette-index grid (. B K W V)."""
    root = ET.parse(BRAND_SVG).getroot()  # noqa: S314
    frame = _subpaths(root.find(_SVG_NS + "path").get("d"))[0]
    group = root.find(_SVG_NS + "g")
    scale = float(re.search(r"scale\(([\d.]+)\)", group.get("transform")).group(1))

    def tf(p: tuple[float, float]) -> tuple[float, float]:
        return (128 + scale * (p[0] - 128), 128 + scale * (p[1] - 128))

    ring_path, violet_path = group.findall(_SVG_NS + "path")
    # evenodd ring = outer octagon minus inner octagon minus the two crossing gaps.
    outer, inner, *gaps = _subpaths(ring_path.get("d"), tf)
    blades = _subpaths(violet_path.get("d"), tf)

    def ring_cover(*clips: list[tuple[float, float]]) -> float:
        return _cover(*clips, outer) - _cover(*clips, inner) - sum(_cover(*clips, h) for h in gaps)

    px = 256 / _GRID
    grid: list[str] = []
    for r in range(_GRID):
        row = ""
        for c in range(_GRID):
            cell = [(c * px, r * px), ((c + 1) * px, r * px), ((c + 1) * px, (r + 1) * px), (c * px, (r + 1) * px)]
            a_frame = _cover(cell, frame)
            a_violet = sum(_cover(cell, b) for b in blades)
            ring_visible = ring_cover(cell) - sum(ring_cover(cell, b) for b in blades)
            coverage = {
                ".": px * px - a_frame,
                "K": a_frame - ring_visible - a_violet,
                "W": ring_visible,
                "V": a_violet,
            }
            row += max(coverage, key=coverage.__getitem__)
        grid.append(row)

    # Frame pixels touching the outside carry the SVG stroke colour (#2A2A2A).
    def on_edge(r: int, c: int) -> bool:
        return any(
            not (0 <= rr < _GRID and 0 <= cc < _GRID) or grid[rr][cc] == "."
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        )

    return [
        "".join("B" if ch == "K" and on_edge(r, c) else ch for c, ch in enumerate(row)) for r, row in enumerate(grid)
    ]


def _components(pixels: tuple[str, ...], color: str, rows: range, cols: range) -> int:
    """Count 8-connected components of `color` inside a rectangular window."""
    todo = {(r, c) for r in rows for c in cols if pixels[r][c] == color}
    count = 0
    while todo:
        count += 1
        stack = [todo.pop()]
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (r + dr, c + dc) in todo:
                        todo.remove((r + dr, c + dc))
                        stack.append((r + dr, c + dc))
    return count


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


# --- Geometry -------------------------------------------------------------------


def test_logo_matrix_is_exact_rasterization_of_brand_svg() -> None:
    expected = _rasterize_brand_svg()
    assert list(banner.LOGO_PIXELS) == expected, "Regenerated matrix:\n" + "\n".join(f'    "{r}",' for r in expected)


@pytest.mark.parametrize(
    ("corner", "rows", "cols", "violet_parts", "ring_parts"),
    [
        ("top-left", range(11), range(11), 1, 2),  # blade over: ring broken
        ("bottom-right", range(13, 24), range(13, 24), 1, 2),  # blade over: ring broken
        ("top-right", range(11), range(13, 24), 2, 1),  # blade under: blade broken
        ("bottom-left", range(13, 24), range(11), 2, 1),  # blade under: blade broken
    ],
)
def test_logo_interlace_over_under(corner: str, rows: range, cols: range, violet_parts: int, ring_parts: int) -> None:
    pixels = banner.LOGO_PIXELS
    assert _components(pixels, "V", rows, cols) == violet_parts, corner
    assert _components(pixels, "W", rows, cols) == ring_parts, corner


def test_logo_is_24_columns_by_12_lines() -> None:
    plain_lines = get_banner_text(use_color=False).splitlines()
    logo = [line[:_GRID] for line in plain_lines]
    assert len(plain_lines) == 12
    assert set("".join(logo)) <= {" ", "▀", "▄", "█"}
    assert logo[0].strip() and logo[-1].strip()


# --- Colour & text --------------------------------------------------------------


def test_colored_banner_uses_exact_brand_palette() -> None:
    colored = get_banner_text(use_color=True)
    triples = set(re.findall(r"\x1b\[(?:[0-9;]*;)?([34]8;2;\d+;\d+;\d+)", colored))
    for required in ("38;2;140;74;240", "38;2;230;230;230", "38;2;42;42;42", "48;2;10;10;10"):
        assert required in triples
    allowed_rgb = {"10;10;10", "42;42;42", "230;230;230", "140;74;240", "138;138;148"}
    assert {t.split(";", 2)[2] for t in triples} <= allowed_rgb


def test_text_block_is_right_aligned_with_logo() -> None:
    plain_lines = get_banner_text(use_color=False).splitlines()
    start = next(i for i, line in enumerate(plain_lines) if TEXT_BLOCK[0] in line)
    column = plain_lines[start].index(TEXT_BLOCK[0])
    assert column > _GRID
    for offset, text in enumerate(TEXT_BLOCK):
        assert plain_lines[start + offset][column:] == text
    assert start == (12 - len(TEXT_BLOCK)) // 2


def test_strip_ansi_of_colored_equals_plain() -> None:
    colored = get_banner_text(use_color=True)
    plain = get_banner_text(use_color=False)
    assert "\033[" in colored
    assert "\033[" not in plain
    assert strip_ansi(colored) == plain


def test_strip_ansi_handles_empty_and_plain_text() -> None:
    assert strip_ansi("") == ""
    assert strip_ansi("no escapes ▀▄") == "no escapes ▀▄"
    assert strip_ansi("\033[1;38;2;1;2;3mX\033[0m\033[K") == "X"


# --- Colour detection -----------------------------------------------------------


def test_no_color_env_disables_escapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\033[" not in get_banner_text()
    tty = _FakeTTY()
    print_banner(file=tty)
    assert "\033[" not in tty.getvalue()
    assert "O R I O N X N" in tty.getvalue()


def test_empty_no_color_is_ignored_per_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "")
    assert "\033[" in get_banner_text()


def test_print_banner_detects_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(banner, "_enable_windows_vt", lambda _stream: True)
    redirected = io.StringIO()
    print_banner(file=redirected)
    assert "\033[" not in redirected.getvalue()
    assert "CODING HARNESS" in redirected.getvalue()

    tty = _FakeTTY()
    print_banner(file=tty)
    assert "\033[" in tty.getvalue()


def test_print_banner_explicit_use_color_overrides_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    forced = io.StringIO()
    print_banner(file=forced, use_color=True)
    assert "\033[" in forced.getvalue()


# --- Windows console VT mode ----------------------------------------------------


def test_auto_color_falls_back_to_plain_when_vt_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(banner, "_enable_windows_vt", lambda _stream: False)
    tty = _FakeTTY()
    print_banner(file=tty)
    assert "\033[" not in tty.getvalue()
    assert "O R I O N X N" in tty.getvalue()


def test_explicit_color_is_emitted_even_when_vt_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(banner, "_enable_windows_vt", lambda _stream: False)
    forced = _FakeTTY()
    print_banner(file=forced, use_color=True)
    assert "\033[" in forced.getvalue()


def test_print_banner_requests_vt_for_the_target_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    seen: list[object] = []
    monkeypatch.setattr(banner, "_enable_windows_vt", lambda stream: seen.append(stream) or True)
    tty = _FakeTTY()
    print_banner(file=tty)
    assert seen == [tty]


def test_enable_windows_vt_is_noop_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert banner._enable_windows_vt(io.StringIO()) is True


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 console API")
def test_enable_windows_vt_rejects_non_console_streams(tmp_path: Path) -> None:
    assert banner._enable_windows_vt(io.StringIO()) is False  # no fileno()
    with open(tmp_path / "out.txt", "w", encoding="utf-8") as real_file:
        assert banner._enable_windows_vt(real_file) is False  # fd is not a console


def test_auto_tty_prints_static_kit_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(banner, "_enable_windows_vt", lambda _stream: True)
    tty = _FakeTTY()
    print_banner(file=tty)
    assert tty.getvalue() == get_banner_text(use_color=True)


# --- CLI integration ------------------------------------------------------------


def test_cli_parser_has_no_banner_flag() -> None:
    args = build_parser().parse_args(["--goal", "audit codebase", "--no-banner"])
    assert args.no_banner is True
    assert build_parser().parse_args(["--goal", "x"]).no_banner is False


async def test_cli_prints_banner_to_stderr_in_human_mode(capsys: pytest.CaptureFixture[str]) -> None:
    rc = await run_cli(["--goal", "   "])
    captured = capsys.readouterr()
    assert rc == 1
    assert "O R I O N X N" in captured.err
    assert "O R I O N X N" not in captured.out


async def test_cli_no_banner_flag_suppresses_banner(capsys: pytest.CaptureFixture[str]) -> None:
    rc = await run_cli(["--goal", "   ", "--no-banner"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "O R I O N X N" not in captured.err + captured.out


async def test_cli_json_mode_never_prints_banner(capsys: pytest.CaptureFixture[str]) -> None:
    rc = await run_cli(["--goal", "   ", "--json"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "O R I O N X N" not in captured.err + captured.out
    assert json.loads(captured.out)["ok"] is False
