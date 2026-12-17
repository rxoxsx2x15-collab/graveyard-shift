#!/usr/bin/env python3
"""graveyard-shift: detect Claude Code sessions stopped by the usage limit
and left open (they auto-resume at the reset if "Continue automatically at
usage limit" is on, which is the default — clocking in for the graveyard
shift while you sleep).

Detection is a heuristic based on local files:
  - ~/.claude/sessions/<pid>.json  (live session registry)
  - ~/.claude/projects/*/<sessionId>.jsonl  (transcript tail)

If anything on disk does not match the expected format, this tool fails loud
(exit code 2) instead of reporting a false all-clear.

Stdlib only. macOS / Linux.
"""

import argparse
import glob
import json
import os
import re
import signal
import sys
import time
from collections import deque
from pathlib import Path

LIMIT_RES = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"usage limit",
    r"rate limit",
    r"hit your\b[^.]*\blimit",   # "You've hit your 5-hour limit", "hit your session limit", ...
    r"limit reached",
    r"claude\.ai usage limit",
))

RESET_RE = re.compile(r"resets?\s+(?:at\s+)?([0-9]{1,2}(?::[0-9]{2})?\s*(?:am|pm|AM|PM)|[0-9]{1,2}:[0-9]{2})", re.IGNORECASE)

TAIL_LINES = 200

# A real limit-stop notice is a single short line ("You've hit your 5-hour
# limit · resets 9pm"). An assistant reply longer than this that happens to
# mention limits is a conversation about limits, not a stop.
LIMIT_STOP_MAX_TEXT = 300


def claude_dir() -> Path:
    home = os.environ.get("GRAVEYARD_SHIFT_HOME") or os.environ.get("ZOMBIE_WATCH_HOME")
    base = Path(home) if home else Path.home()
    return base / ".claude"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def terminate(pid: int) -> None:
    """Send SIGTERM. Kept as a separate function so tests can replace it."""
    os.kill(pid, signal.SIGTERM)


def _entry_text(entry) -> str:
    """Flatten an entry to searchable text."""
    try:
        return json.dumps(entry, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(entry)


def _is_human_user_entry(entry) -> bool:
    """True for a real user prompt, False for tool results / system entries."""
    if not isinstance(entry, dict) or entry.get("type") != "user":
        return False
    msg = entry.get("message")
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and str(block.get("text", "")).strip():
                return True
            if isinstance(block, str) and block.strip():
                return True
    return False


def _assistant_has_text(entry) -> bool:
    if not isinstance(entry, dict) or entry.get("type") != "assistant":
        return False
    msg = entry.get("message")
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(b, dict) and b.get("type") == "text" and str(b.get("text", "")).strip()
            for b in content
        )
    return False


def _entry_message_text(entry) -> str:
    """The human-readable message text of an entry (no metadata)."""
    if not isinstance(entry, dict):
        return ""
    msg = entry.get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


def _is_limit_stop(entry) -> bool:
    """True when an entry looks like an actual usage-limit stop, as opposed
    to a conversation merely talking about limits."""
    if not isinstance(entry, dict):
        return any(r.search(_entry_text(entry)) for r in LIMIT_RES)
    if _is_human_user_entry(entry):
        return False  # a user mentioning limits is not a stop
    if not any(r.search(_entry_text(entry)) for r in LIMIT_RES):
        return False
    if entry.get("isApiErrorMessage"):
        return True
    if entry.get("type") == "assistant":
        return len(_entry_message_text(entry)) <= LIMIT_STOP_MAX_TEXT
    return True


def read_tail_entries(path: Path):
    """Return (entries, problem). Reads the last TAIL_LINES lines."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            lines = deque(f, maxlen=TAIL_LINES)  # bounded memory on huge transcripts
    except OSError as e:
        return None, f"cannot read transcript {path}: {e}"
    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue  # partial/corrupt single line: skip, others may parse
    if not entries:
        return None, f"transcript {path} has no parseable entries"
    return entries, None


def find_transcript(cdir: Path, session_id: str):
    matches = glob.glob(str(cdir / "projects" / "*" / f"{session_id}.jsonl"))
    return Path(matches[0]) if matches else None


def check_session(cdir: Path, data: dict):
    """Return (zombie_info_or_None, problem_or_None) for one live session."""
    pid = data["pid"]
    sid = data["sessionId"]
    tpath = find_transcript(cdir, sid)
    if tpath is None:
        return None, f"pid {pid} (session {sid}): transcript not found"
    entries, problem = read_tail_entries(tpath)
    if problem:
        return None, f"pid {pid} (session {sid}): {problem}"

    last_limit_idx = -1
    last_limit_text = ""
    for i, entry in enumerate(entries):
        if _is_limit_stop(entry):
            last_limit_idx = i
            last_limit_text = _entry_text(entry)
    if last_limit_idx < 0:
        return None, None  # no limit stop in the tail: not a zombie

    # Anything from the user, or any assistant reply, after the limit stop
    # means the session is not sitting abandoned at the limit.
    for entry in entries[last_limit_idx + 1:]:
        if _is_human_user_entry(entry) or _assistant_has_text(entry):
            return None, None

    if str(data.get("status", "")).lower() == "busy":
        return None, None  # registry says it is working right now

    reset = "unknown"
    m = RESET_RE.search(last_limit_text)
    if m:
        reset = m.group(1)

    updated_ms = data.get("statusUpdatedAt") or data.get("updatedAt") or 0
    idle_min = None
    if updated_ms:
        idle_min = max(0, int((time.time() * 1000 - updated_ms) // 60000))

    return {
        "pid": pid,
        "sessionId": sid,
        "cwd": data.get("cwd", "?"),
        "idle_min": idle_min,
        "resets": reset,
        "reason": "transcript ends at a usage-limit stop, no user reply after it",
    }, None


def scan(cdir: Path):
    """Return (zombies, problems). Never raises for format issues."""
    zombies = []
    problems = []
    sdir = cdir / "sessions"
    if not sdir.is_dir():
        return zombies, [f"session registry not found: {sdir}"]

    files = sorted(sdir.glob("*.json"))
    if not files:
        others = [p for p in sdir.iterdir() if p.is_file()]
        if others:
            # Registry exists but holds unexpected files: the format may have
            # changed under us. Fail loud rather than claim all-clear.
            return zombies, [f"no session .json files in {sdir}, but unexpected files are present "
                             f"({', '.join(p.name for p in others[:5])}); format may have changed"]
        # Registry exists and is empty: sessions remove their file on exit,
        # so this is a verified "no live sessions" state.
        return zombies, []

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            problems.append(f"{f.name}: unreadable session file: {e}")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("pid"), int) or not data.get("sessionId"):
            problems.append(f"{f.name}: unexpected format (missing pid/sessionId)")
            continue
        if not pid_alive(data["pid"]):
            continue  # dead process: not a zombie, just a leftover file
        info, problem = check_session(cdir, data)
        if problem:
            problems.append(problem)
        elif info:
            zombies.append(info)
    return zombies, problems


def fmt_idle(mins):
    if mins is None:
        return "idle unknown"
    if mins < 60:
        return f"idle {mins}m"
    return f"idle {mins // 60}h{mins % 60:02d}m"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Detect limit-stopped Claude Code sessions left open.")
    ap.add_argument("--check", action="store_true", help="list only, never prompt to kill")
    args = ap.parse_args(argv)

    zombies, problems = scan(claude_dir())

    if problems:
        print("!! graveyard-shift could not fully verify your sessions:", file=sys.stderr)
        for p in problems:
            print(f"!!   - {p}", file=sys.stderr)
        print("!! Result below may be incomplete. Not offering to kill anything.", file=sys.stderr)

    if zombies:
        print(f"{len(zombies)} session(s) on the graveyard shift — stopped at the usage limit and left open:")
        for z in zombies:
            print(f"  PID {z['pid']} · {z['cwd']} · {fmt_idle(z['idle_min'])} · resets {z['resets']} · {z['reason']}")
    else:
        if not problems:
            print("No sessions on the graveyard shift.")

    if problems:
        return 2
    if not zombies or args.check:
        return 0

    try:
        answer = input("Kill these sessions? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    if answer != "y":
        print("Left running. (Tip: turn off \"Continue automatically at usage limit\" in /config to stop auto-resume entirely.)")
        return 0

    for z in zombies:
        try:
            terminate(z["pid"])
            print(f"  sent SIGTERM to PID {z['pid']}")
        except OSError as e:
            print(f"  could not stop PID {z['pid']}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
