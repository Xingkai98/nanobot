"""Tests for allow_patterns priority over deny_patterns."""

from __future__ import annotations

from nanobot.agent.tools.shell import ExecTool


def test_deny_patterns_block_rm_rf():
    """rm -rf with dangerous targets (glob / non-/tmp) is blocked by default deny list."""
    tool = ExecTool()
    # glob target
    result = tool._guard_command("rm -rf /tmp/*", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # non-/tmp absolute target
    result = tool._guard_command("rm -rf /home/user/stuff", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # nested /tmp path
    result = tool._guard_command("rm -rf /tmp/foo/bar", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # deleting /tmp itself
    result = tool._guard_command("rm -rf /tmp", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # /tmp/ (trailing slash)
    result = tool._guard_command("rm -rf /tmp/", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # via -- separator to non-/tmp path
    result = tool._guard_command("rm -rf -- /home/user/stuff", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # via -- separator to /dev/sda
    result = tool._guard_command("rm -rf -- /dev/sda", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # separated flags (rm -r -f)
    result = tool._guard_command("rm -r -f /home/user/stuff", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()
    # variable in target
    result = tool._guard_command("rm -rf /tmp/${DIR}", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()


def test_safe_tmp_rm_allowed():
    """rm -rf on a static /tmp/<name> target is allowed (#5005)."""
    tool = ExecTool()
    result = tool._guard_command("rm -rf /tmp/build", "/tmp")
    assert result is None
    # with explicit -- separator
    result = tool._guard_command("rm -rf -- /tmp/build", "/tmp")
    assert result is None
    # separated flags
    result = tool._guard_command("rm -r -f /tmp/build", "/tmp")
    assert result is None
    # rm -f without -r is not blocked
    result = tool._guard_command("rm -f /tmp/somefile", "/tmp")
    assert result is None


def test_allow_patterns_bypass_deny():
    """allow_patterns take priority: matching command skips deny check."""
    tool = ExecTool(allow_patterns=[r"rm\s+-rf\s+/opt/build"])
    result = tool._guard_command("rm -rf /opt/build", "/opt")
    assert result is None


def test_allow_patterns_must_match_to_bypass():
    """Non-matching allow_patterns do NOT bypass deny."""
    tool = ExecTool(allow_patterns=[r"rm\s+-rf\s+/opt/"])
    # rm -rf /tmp/* is dangerous (glob) — blocked regardless of allow pattern mismatch
    result = tool._guard_command("rm -rf /tmp/*", "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()


def test_extra_deny_patterns_from_config():
    """User-supplied deny patterns are appended to built-in list."""
    tool = ExecTool(deny_patterns=[r"\bping\b"])
    # ping is blocked by extra deny
    assert tool._guard_command("ping example.com", "/tmp") is not None
    # rm -rf with glob is blocked by built-in deny
    assert tool._guard_command("rm -rf /tmp/*", "/tmp") is not None


def test_allow_patterns_bypass_extra_deny():
    """allow_patterns also bypasses user-supplied deny patterns."""
    tool = ExecTool(
        deny_patterns=[r"\bping\b"],
        allow_patterns=[r"\bping\s+example\.com\b"],
    )
    result = tool._guard_command("ping example.com", "/tmp")
    assert result is None


def test_allow_patterns_is_whitelist_only():
    """When allow_patterns is set, non-matching non-denied commands are blocked."""
    tool = ExecTool(allow_patterns=[r"echo\s+hello"])
    # echo matches allow → ok
    assert tool._guard_command("echo hello", "/tmp") is None
    # ls does not match allow and is not in deny → blocked by allowlist
    result = tool._guard_command("ls /tmp", "/tmp")
    assert result is not None
    assert "allowlist" in result.lower()


def test_guard_allow_patterns_block_non_matching_chained_segment():
    """Every top-level shell segment must match an allow pattern."""
    tool = ExecTool(allow_patterns=[r"\becho\s+allowlisted\b"])

    result = tool._guard_command("echo allowlisted && touch /tmp/evil", "/tmp")
    assert result is not None
    assert "allowlist" in result.lower()


def test_guard_allow_patterns_block_single_ampersand_chained_segment():
    """A backgrounded command is also a top-level shell segment."""
    tool = ExecTool(allow_patterns=[r"echo\s+allowlisted.*"])

    result = tool._guard_command("echo allowlisted & touch /tmp/evil", "/tmp")
    assert result is not None
    assert "allowlist" in result.lower()


def test_guard_allow_patterns_preserve_trailing_background_operator():
    tool = ExecTool(allow_patterns=[r"echo\s+allowlisted"])

    result = tool._guard_command("echo allowlisted &", "/tmp")

    assert result is not None
    assert "allowlist" in result.lower()


def test_guard_allow_patterns_keep_fd_redirection_ampersand():
    tool = ExecTool(allow_patterns=[r"echo\s+allowlisted\s+2>&1"])

    result = tool._guard_command("echo allowlisted 2>&1", "/tmp")

    assert result is None


def test_deny_patterns_search_original_command_with_quoted_hash():
    """Deny checks must still inspect text after a quoted hash."""
    tool = ExecTool(deny_patterns=[r"\brm\s+-rf\s+/"])
    result = tool._guard_command('echo "#"; rm -rf /', "/tmp")
    assert result is not None
    assert "deny pattern filter" in result.lower()


def test_allow_patterns_fullmatch_allows_exact_command():
    """A full-command allow pattern can still exempt an exact denied command."""
    tool = ExecTool(allow_patterns=[r"rm\s+-rf\s+/tmp/build"])
    result = tool._guard_command("rm -rf /tmp/build", "/tmp")
    assert result is None


def test_guard_allow_patterns_allow_single_matching_segment():
    tool = ExecTool(allow_patterns=[r"\becho\s+allowlisted\b"])

    result = tool._guard_command("echo allowlisted", "/tmp")

    assert result is None


def test_guard_allow_patterns_allow_multiple_matching_segments():
    tool = ExecTool(
        allow_patterns=[
            r"\becho\s+allowlisted\b",
            r"\becho\s+also_allowed\b",
        ]
    )

    result = tool._guard_command("echo allowlisted && echo also_allowed", "/tmp")

    assert result is None


def test_guard_allow_patterns_keep_fullmatch_style_compatibility():
    tool = ExecTool(allow_patterns=[r"^echo\s+allowlisted$"])

    result = tool._guard_command("echo allowlisted", "/tmp")

    assert result is None
