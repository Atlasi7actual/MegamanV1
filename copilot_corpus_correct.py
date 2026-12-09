"""Normalize spacing between tagged prompt-response pairs.

Makes sure exactly one blank line separates each ``</IDEAL_RESPONSE>`` from the
next ``<USER_PROMPT>``. Text inside the tags is never touched, and a UTF-8 BOM
is preserved. The file is edited **in place**.

Usage: ``python copilot_corpus_correct.py [file]``. The default ``file`` is
``input.txt`` *next to this script* (the project root), not ``data/input.txt``.
Pass the path explicitly for the training corpus.
"""

import argparse
from pathlib import Path
import re
import sys


PAIR_BOUNDARY = re.compile(
    r"(</IDEAL_RESPONSE>)(?P<newline>\r\n|\n|\r)"
    r"(?:[ \t]*(?:\r\n|\n|\r))*[ \t]*(<USER_PROMPT>)"
)


def correct_file(path: Path) -> tuple[int, int]:
    """Rewrite ``path`` with one blank line between pairs.

    Returns ``(pair_boundaries_checked, boundaries_changed)``. The file is only
    written when something changed.
    """
    raw = path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig" if has_bom else "utf-8")
    changed = 0

    def add_spacing(match: re.Match[str]) -> str:
        """Replace one boundary with exactly one blank line, counting real changes."""
        nonlocal changed
        newline = match.group("newline")
        replacement = f"{match.group(1)}{newline}{newline}{match.group(3)}"
        if match.group(0) != replacement:
            changed += 1
        return replacement

    corrected = PAIR_BOUNDARY.sub(add_spacing, text)
    if corrected != text:
        path.write_bytes((b"\xef\xbb\xbf" if has_bom else b"") + corrected.encode("utf-8"))

    return len(list(PAIR_BOUNDARY.finditer(corrected))), changed


def main() -> int:
    """Parse the optional file argument, correct it, and print a summary."""
    default_path = Path(__file__).resolve().with_name("input.txt")
    parser = argparse.ArgumentParser(
        description="Add one blank line between tagged prompt-response pairs."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=default_path,
        help=f"UTF-8 corpus file to correct (default: {default_path.name})",
    )
    args = parser.parse_args()

    try:
        pair_count, changed_count = correct_file(args.file)
    except (OSError, UnicodeDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(
        f"Checked {pair_count} pair boundaries; "
        f"updated {changed_count} spacing boundary/boundaries in {args.file}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
