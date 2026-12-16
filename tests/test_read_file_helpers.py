"""Unit tests for the extracted ``read_file`` helpers (path resolution,
security gate, paged reading, HTML stripping, chunk formatting)."""

from __future__ import annotations

from pathlib import Path

from agentic_rag.agent.tools.read_file import (
    _format_file_chunk,
    _is_path_allowed,
    _read_lines,
    _resolve_read_path,
    _strip_html,
)


def test_resolve_read_path_relative_uses_root(tmp_path):
    resolved = _resolve_read_path("sub/dir/file.txt", tmp_path)
    assert resolved == (tmp_path / "sub/dir/file.txt").resolve()


def test_resolve_read_path_absolute_passthrough(tmp_path):
    target = tmp_path / "abs.txt"
    resolved = _resolve_read_path(str(target), Path("/other/root"))
    assert resolved == target.resolve()


def test_is_path_allowed_inside_root(tmp_path):
    assert _is_path_allowed(tmp_path / "file.txt", tmp_path) is True


def test_is_path_allowed_root_itself(tmp_path):
    assert _is_path_allowed(tmp_path.resolve(), tmp_path.resolve()) is True


def test_is_path_allowed_outside_root_and_temp():
    # /etc/hosts is outside any tmp root and outside settings.temp_folder
    assert _is_path_allowed(Path("/etc/hosts"), Path("/nonexistent_root_xyz")) is False


def test_read_lines_pagination(tmp_path):
    f = tmp_path / "lines.txt"
    f.write_text("\n".join(f"line{i}" for i in range(10)), encoding="utf-8")

    lines, has_more = _read_lines(f, start=2, count=3)
    assert lines == ["line2", "line3", "line4"]
    assert has_more is True  # line5 exists beyond the window

    lines, has_more = _read_lines(f, start=8, count=3)
    assert lines == ["line8", "line9"]
    assert has_more is False


def test_read_lines_exact_boundary_has_more(tmp_path):
    f = tmp_path / "exact.txt"
    f.write_text("a\nb\nc", encoding="utf-8")
    lines, has_more = _read_lines(f, start=0, count=3)
    assert lines == ["a", "b", "c"]
    assert has_more is False


def test_strip_html_removes_style_script_tags_and_entities():
    html = (
        "<html><head><style>body{color:red}</style></head>"
        "<body><script>alert(1)</script><p>Hello &amp; welcome</p>"
        "<div>to&nbsp;the &lt;site&gt;</div></body></html>"
    )
    text = _strip_html(html)
    assert "color:red" not in text
    assert "alert" not in text
    assert "<p>" not in text and "<div>" not in text
    assert "&amp;" not in text and "&nbsp;" not in text
    assert "Hello & welcome" in text
    assert "<site>" in text  # &lt; decoded back to a literal '<'


def test_format_file_chunk_plain_text_with_continuation(tmp_path):
    f = tmp_path / "doc.txt"
    out = _format_file_chunk(f, ["l1", "l2"], offset=0, has_more=True)
    assert out == "l1\nl2\n\n... (showing lines 1-2 — use offset=2 to read next chunk)"


def test_format_file_chunk_end_of_file_hint(tmp_path):
    f = tmp_path / "doc.txt"
    out = _format_file_chunk(f, ["l1"], offset=5, has_more=False)
    assert "end of file" in out
    assert "lines 6-6" in out


def test_format_file_chunk_strips_html_suffix(tmp_path):
    f = tmp_path / "page.html"
    out = _format_file_chunk(f, ["<p>Hello &amp; bye</p>"], offset=0, has_more=False)
    assert "<p>" not in out
    assert "Hello & bye" in out
