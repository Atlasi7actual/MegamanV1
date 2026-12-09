## fix_and_clean_corpus.py
"""
fix_and_clean_corpus.py
-----------------------
Cleans raw_backup.txt by stripping non-tag headers/footers, repairing shell-expanded
variables ($1, $?), deduplicating identical prompts, and writing clean data/input.txt.

WARNING: running this script OVERWRITES data/input.txt without making a backup.
Its input, data/raw_backup.txt, is not shipped. This was a one-off repair for a
corpus where a shell had expanded `$1`, `$2` and `$?` inside PowerShell answers.
The fixes in repair_text() are hard-coded to those specific pairs. Keep it as a
template for similar repairs, and copy data/input.txt somewhere safe first.
"""

from pathlib import Path
import re


PAIR_RE = re.compile(
    r"<USER_PROMPT>\s*(.*?)\s*</USER_PROMPT>\s*<IDEAL_RESPONSE>\s*(.*?)\s*</IDEAL_RESPONSE>",
    re.DOTALL,
)


def repair_text(prompt: str, response: str) -> tuple[str, str]:
    """Fixes known variable-expansion typos and stiff grammar in training pairs."""
    response = response.replace("so 2, and later variables", "so `$1`, `$2`, and later variables")
    if "$? and $LASTEXITCODE" in prompt and "$?" not in response:
        response = (
            "In PowerShell, `$?` returns a Boolean (`True` or `False`) indicating whether the "
            "previous cmdlet succeeded, whereas `$LASTEXITCODE` returns the numeric integer exit "
            "code from the last native Windows executable."
        )
    if "Why can $? be True" in prompt and "$?" not in response:
        response = (
            "`$?` only tracks whether the PowerShell command invocation itself ran without a "
            "terminating cmdlet error; always check `$LASTEXITCODE` after native `.exe` tools "
            "to verify a `0` exit status."
        )
    return prompt.strip(), response.strip()


def build_clean_dataset(src: Path, dst: Path) -> None:
    """Extracts valid tagged pairs, repairs known glitches, and writes clean input.txt."""
    raw = src.read_text(encoding="utf-8")
    matches = PAIR_RE.findall(raw)

    seen = set()
    clean_pairs = []
    for p_raw, r_raw in matches:
        prompt, response = repair_text(p_raw, r_raw)
        key = " ".join(prompt.lower().split())
        if not prompt or not response or key in seen:
            continue
        seen.add(key)
        clean_pairs.append(
            f"<USER_PROMPT>\n{prompt}\n</USER_PROMPT>\n"
            f"<IDEAL_RESPONSE>\n{response}\n</IDEAL_RESPONSE>"
        )

    dst.write_text("\n\n".join(clean_pairs) + "\n", encoding="utf-8")
    print(f"Clean unique pairs written: {len(clean_pairs)} -> {dst}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    build_clean_dataset(base / "data" / "raw_backup.txt", base / "data" / "input.txt")
