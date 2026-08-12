from pathlib import Path

import tiktoken

from nanobot.utils import helpers
from nanobot.utils.helpers import (
    _write_text_atomic,
    content_with_media_breadcrumbs,
    split_message,
    truncate_text_to_tokens,
)


def test_split_message_no_code_blocks_unchanged():
    content = "alpha beta gamma delta"

    assert split_message(content, max_len=12) == ["alpha beta", "gamma delta"]


def test_split_message_nonpositive_maxlen_returns_unsplit():
    content = "alpha beta gamma delta"

    assert split_message(content, max_len=0) == [content]
    assert split_message(content, max_len=-1) == [content]


def test_split_message_preserves_indentation_after_newline():
    content = "line one\n    indented line two continues here"
    chunks = split_message(content, max_len=20)
    assert len(chunks) >= 2
    # The newline is consumed, but the following line keeps its indentation.
    assert chunks[1].startswith("    indented")


def test_split_message_avoids_whitespace_only_chunk():
    # An indented line longer than the limit must not split into a bare
    # whitespace chunk at the leading indentation.
    content = "    " + "A" * 60
    chunks = split_message(content, max_len=20)
    assert all(c.strip() for c in chunks)
    assert "".join(chunks) == content


def test_split_message_drops_long_leading_whitespace_run():
    # A leading whitespace run at least max_len long must not be emitted as a
    # whitespace-only chunk.
    chunks = split_message(" " * 30 + "A", max_len=20)
    assert chunks == ["A"]


def test_split_message_drops_whitespace_only_line_before_newline():
    chunks = split_message("    \n" + "A" * 100, max_len=20)
    assert all(c.strip() for c in chunks)
    assert "".join(chunks) == "A" * 100


def test_split_message_drops_trailing_whitespace_only_chunk():
    chunks = split_message("A" * 20 + " " * 5, max_len=20)
    assert chunks == ["A" * 20]


def test_split_message_space_before_newline_preserves_indentation():
    # A space boundary immediately before a newline must not erase the newline
    # or the following indentation.
    chunks = split_message("hello \n    tail", max_len=6)
    assert chunks[0] == "hello"
    assert chunks[1].startswith("    ")  # indentation preserved
    assert "".join(chunks) == "hello" + "    tail"


def test_truncate_text_to_tokens_keeps_text_within_budget():
    text = "hello world " * 100

    result = truncate_text_to_tokens(text, 10_000)

    assert result == text


def test_truncate_text_to_tokens_truncates_over_budget():
    enc = tiktoken.get_encoding("cl100k_base")
    text = "word " * 1_000

    result = truncate_text_to_tokens(text, 50)

    assert result.endswith("\n... (truncated)")
    assert len(enc.encode(result)) <= 50


def test_truncate_text_to_tokens_non_positive_budget_returns_text():
    text = "anything"

    assert truncate_text_to_tokens(text, 0) == text


def test_content_with_media_breadcrumbs_preserves_valid_paths():
    assert content_with_media_breadcrumbs(
        "user",
        "review these",
        ["/media/report.pdf", "/media/clip.mp4"],
    ) == (
        "review these\n"
        "[image: /media/report.pdf]\n"
        "[image: /media/clip.mp4]"
    )


def test_content_with_media_breadcrumbs_only_rewrites_plain_user_content():
    structured = [{"type": "text", "text": "hello"}]

    assert content_with_media_breadcrumbs(
        "assistant",
        "done",
        ["/media/output.png"],
    ) == "done"
    assert content_with_media_breadcrumbs(
        "user",
        structured,
        ["/media/input.png"],
    ) is structured


def test_write_text_atomic_fsyncs_file_and_parent_directory(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "pairing.json"
    fsync_calls: list[int] = []
    closed_fds: list[int] = []

    def fake_fsync(fd: int) -> None:
        fsync_calls.append(fd)

    monkeypatch.setattr(helpers.os, "fsync", fake_fsync)
    monkeypatch.setattr(helpers.os, "open", lambda path, flags: 12345)
    monkeypatch.setattr(helpers.os, "close", lambda fd: closed_fds.append(fd))

    _write_text_atomic(target, '{"approved": {}}')

    assert target.read_text(encoding="utf-8") == '{"approved": {}}'
    assert len(fsync_calls) == 2
    assert fsync_calls[0] != 12345
    assert fsync_calls[1] == 12345
    assert closed_fds == [12345]


def test_write_text_atomic_keeps_file_when_directory_fsync_is_unsupported(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "pairing.json"
    fsync_calls: list[int] = []

    def fake_open(path, flags):
        raise OSError("directory fsync unsupported")

    monkeypatch.setattr(helpers.os, "fsync", lambda fd: fsync_calls.append(fd))
    monkeypatch.setattr(helpers.os, "open", fake_open)

    _write_text_atomic(target, '{"pending": {}}')

    assert target.read_text(encoding="utf-8") == '{"pending": {}}'
    assert len(fsync_calls) == 1
