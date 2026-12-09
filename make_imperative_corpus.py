"""
make_imperative_corpus.py
-------------------------
Rewrites a tagged corpus so that:
  * every USER_PROMPT is an imperative instruction ("Explain ...") instead of a question;
  * every instruction targets ONE command + ONE flag/parameter. Combined-flag pairs
    (e.g. "ss -tulpn", "grep -rnIi", "-Path and -Algorithm") are split into per-flag
    pairs; per-flag pairs that already exist are kept and not duplicated.

Usage: python make_imperative_corpus.py [input.txt] [input_imperative.txt] [knobs]
Examples:
  --variants 3                      3 phrasings per flag (data augmentation)
  --context full                    "-r flag in grep -rnIi" instead of "in grep"
  --combined keep                   keep combined pairs as "Explain each flag in ss -tulpn."
  --strip " read-only" --only-flags
  --rubric-in eval_rubrics/flags_audit.json   also rewrite the eval prompts to match
  --dry-run                         preview without writing

Paths are relative to the current directory: the defaults read ./input.txt and
write ./input_imperative.txt. To convert the training corpus, pass
data/input.txt explicitly.

Format note: this tool targets the OLDER answer shape. It recognizes per-flag
pairs only when the answer contains "| Flag:" ("Command: X | Flag: -f | Effect: ..."),
and it splits combined answers only when flags are listed as " - -t: ..." segments.
The current data/input.txt uses "| 1. Flag -t: ..." numbering, so almost every
pair is logged as UNHANDLED and passed through with just its prompt reworded.
Always run with --dry-run first.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

PAIR_RE = re.compile(
    r"<USER_PROMPT>\s*(.*?)\s*</USER_PROMPT>\s*<IDEAL_RESPONSE>\s*(.*?)\s*</IDEAL_RESPONSE>",
    re.DOTALL,
)

# "What is the purpose of -t in ss?" / "... -a in netstat -ano on Windows?"
PER_FLAG_RE = re.compile(
    r"^What (?:is the purpose of|does) (?P<flag>[-/]\S+) (?:do )?in (?P<cmd>[\w-]+)(?P<rest>.*?)\??$"
)

# Hand-written rewrites for prompts that are not per-flag questions.
OVERRIDES = {
    "What does 2>/dev/null do at the end of a Linux command?":
        "Explain what 2>/dev/null does at the end of a Linux command.",
    'What does /FI do in tasklist /FI "PID eq 4182"?':
        "Explain the /FI flag in tasklist.",
    "What does whoami /priv show on Windows?":
        "Explain the /priv flag in whoami on Windows.",
    "What does the -WhatIf parameter do in PowerShell?":
        "Explain the -WhatIf parameter in PowerShell.",
    "What is TCP port 22 used for?":
        "Identify the service that uses TCP port 22.",
    "What service uses TCP port 445?":
        "Identify the service that uses TCP port 445.",
    "What is the difference between Windows Event ID 4624 and 4625?":
        "Contrast Windows Event ID 4624 with Event ID 4625.",
    "What does Windows Event ID 7045 indicate?":
        "Explain what Windows Event ID 7045 indicates.",
    "What is the difference between HTTP 401 and HTTP 403?":
        "Contrast HTTP 401 with HTTP 403.",
    "What does exit code 127 mean in Bash?":
        "Explain what exit code 127 means in Bash.",
    "Why cannot a SHA-256 hash be decrypted?":
        "Explain why a SHA-256 hash cannot be decrypted.",
    "What do repeated HTTP 404 responses from one IP suggest?":
        "Explain what repeated HTTP 404 responses from one IP suggest.",
}

# Combined-command prompts with no per-flag content worth splitting (whole-command summaries).
DROP_PROMPTS = {"What is the purpose of ss -tulpn?"}


# Imperative phrasings for per-flag prompts. Placeholders: {flag} {noun} {cmd} {os}.
DEFAULT_TEMPLATES = [
    "Explain the {flag} {noun} in {cmd}{os}.",
    "Describe what the {flag} {noun} does in {cmd}{os}.",
    "State the effect of the {flag} {noun} in {cmd}{os}.",
    "Summarize the {flag} {noun} for {cmd}{os}.",
]


class Knobs:
    """Runtime settings; populated from the CLI in main()."""

    templates: list[str] = DEFAULT_TEMPLATES
    variants: int = 1           # phrasings emitted per flag pair (augmentation)
    context: str = "base"       # "base" -> "in grep", "full" -> "in grep -rnIi"
    combined: str = "split"     # split | keep | drop
    keep_summaries: bool = False
    only_flags: bool = False
    strip: list[str] = []


def flag_prompts(flag: str, cmd: str, windows: bool, is_cmdlet: bool, start: int = 0) -> list[str]:
    """Return Knobs.variants imperative prompts, rotating through the templates."""
    fields = {
        "flag": flag,
        "noun": "parameter" if is_cmdlet else "flag",
        "cmd": cmd,
        "os": " on Windows" if windows else "",
    }
    t = Knobs.templates
    return [t[(start + i) % len(t)].format(**fields) for i in range(min(Knobs.variants, len(t)))]


def flag_prompt(flag: str, cmd: str, windows: bool, is_cmdlet: bool) -> str:
    """Return only the primary (first-template) imperative prompt for a flag."""
    return flag_prompts(flag, cmd, windows, is_cmdlet)[0]


def imperative_generic(prompt: str) -> str:
    """Rewrite a whole-command question as an instruction (used for keep mode / rubrics)."""
    if prompt in OVERRIDES:
        return OVERRIDES[prompt]
    rules = [
        (r"^What do the flags in (.+?) mean( on Windows)?\?$", lambda m: f"Explain each flag in {m[1]}{m[2] or ''}."),
        (r"^What do (.+?) do in (.+?)\?$", lambda m: f"Explain the {m[1]} parameters in {m[2]}."),
        (r"^What is the purpose of (.+?)\?$", lambda m: f"Explain the purpose of {m[1]}."),
        (r"^What does (.+?) do( on Windows)?\?$", lambda m: f"Explain what {m[1]} does{m[2] or ''}."),
    ]
    m = PER_FLAG_RE.match(prompt)
    if m:
        cmd = m.group("cmd") + (m.group("rest").replace(" on Windows", "") if Knobs.context == "full" else "")
        return flag_prompt(m.group("flag"), cmd, "on Windows" in prompt, False)
    for pattern, build in rules:
        mm = re.match(pattern, prompt)
        if mm:
            return build(mm)
    return prompt


def split_combined(prompt: str, response: str) -> list[tuple[str, str, str]] | None:
    """Split a combined-flag answer into one ``(prompt, response, "cmd flag")`` per flag.

    Only answers starting with ``Command:`` or ``Cmdlet:`` whose flags are
    listed as `` - -x: effect`` segments are understood. Non-flag segments,
    such as sed's ``1,20p`` script, are skipped. Returns ``None`` when nothing
    can be split, so the caller keeps the pair whole.
    """
    m = re.match(r"^(Command|Cmdlet): (.*)$", response)
    if not m:
        return None
    kind = m.group(1)
    body = m.group(2).split(" Outcome: ")[0]
    chunks = re.split(r" - (?=[-/]?[\w,]+(?: Listen)?: )", body)
    cmd = chunks[0].split()[0]
    windows = "on Windows" in prompt
    out = []
    for chunk in chunks[1:]:
        flag, _, effect = chunk.partition(": ")
        effect = effect.strip()
        if not flag.startswith(("-", "/")):
            continue  # e.g. sed's "1,20p" script argument is not a flag
        effect = effect.rstrip(".") + "."
        if kind == "Cmdlet":
            resp = f"Cmdlet: {cmd} | Parameter: {flag} | Effect: {effect}"
        else:
            resp = f"Command: {cmd} | Flag: {flag} | Effect: {effect}"
        out.append((flag_prompt(flag, cmd, windows, kind == "Cmdlet"), resp, f"{cmd} {flag}"))
    return out or None


def convert(pairs: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[str]]:
    """Rewrite all pairs to imperative form and return ``(pairs_out, log_lines)``.

    Pass 1 keeps existing per-flag pairs and hand-written OVERRIDES, which take
    priority. Pass 2 splits, keeps, or drops combined-flag pairs according to
    ``Knobs.combined``, skipping any ``cmd flag`` that pass 1 already covered.
    Duplicate prompts are never emitted.
    """
    result: list[tuple[str, str]] = []
    log: list[str] = []
    seen_keys: set[str] = set()  # normalized "cmd flag" already covered

    taken: set[str] = set()

    def add(prompt: str, response: str) -> None:
        """Append a pair unless its exact prompt was already emitted."""
        if prompt in taken:
            log.append(f"  dup skipped: {prompt}")
            return
        taken.add(prompt)
        result.append((prompt, response))

    def add_flag(flag: str, cmd: str, windows: bool, is_cmdlet: bool, response: str) -> None:
        """Emit ``Knobs.variants`` phrasings for one flag, avoiding prompt collisions."""
        # Rotate the template start until the primary phrasing is unused (e.g. awk -F twice).
        for start in range(len(Knobs.templates)):
            prompts = flag_prompts(flag, cmd, windows, is_cmdlet, start)
            if prompts[0] not in taken:
                break
        for p in prompts:
            add(p, response)

    # Pass 1: native per-flag and override pairs win over split-out ones.
    deferred = []
    for prompt, response in pairs:
        m = PER_FLAG_RE.match(prompt)
        is_flag_pair = bool(m) and (
            (response.startswith("Command:") and "| Flag:" in response)
            or response.startswith("Executing ")
        )
        if is_flag_pair:
            cmd = m.group("cmd")
            if Knobs.context == "full":
                cmd += m.group("rest").replace(" on Windows", "")
            seen_keys.add(f"{m.group('cmd')} {m.group('flag')}")
            add_flag(m.group("flag"), cmd, "on Windows" in prompt, False, response)
            continue
        if prompt in DROP_PROMPTS:
            if Knobs.keep_summaries and not Knobs.only_flags:
                add(imperative_generic(prompt), response)
            else:
                log.append(f"DROP  {prompt}")
            continue
        if prompt in OVERRIDES:
            if Knobs.only_flags and not re.search(r"\s[-/]\w", OVERRIDES[prompt]):
                log.append(f"DROP (only-flags) {prompt}")
                continue
            add(OVERRIDES[prompt], response)
            continue
        deferred.append((prompt, response))

    # Pass 2: combined pairs -> split / keep / drop.
    for prompt, response in deferred:
        if Knobs.combined == "drop":
            log.append(f"DROP  {prompt}")
            continue
        if Knobs.combined == "keep":
            log.append(f"KEEP  {prompt}")
            add(imperative_generic(prompt), response)
            continue
        parts = split_combined(prompt, response)
        if parts is None:
            log.append(f"UNHANDLED (kept, rewritten): {prompt}")
            add(imperative_generic(prompt), response)
            continue
        log.append(f"SPLIT {prompt}")
        for _primary, new_resp, key in parts:
            if key in seen_keys:
                log.append(f"  already covered: {key}")
                continue
            seen_keys.add(key)
            cmd, flag = key.split(" ", 1)
            log.append(f"  + {cmd} {flag}")
            add_flag(flag, cmd, "on Windows" in prompt, new_resp.startswith("Cmdlet:"), new_resp)

    if Knobs.strip:
        cleaned = []
        for p, r in result:
            for phrase in Knobs.strip:
                r = r.replace(phrase, "")
            cleaned.append((p, re.sub(r"\s+([.,;])", r"\1", r).strip()))
        result = cleaned
    return result, log


def convert_rubric(src: Path, dst: Path) -> None:
    """Rewrite rubric prompts into the same imperative style; anchors are untouched."""
    items = json.loads(src.read_text(encoding="utf-8-sig"))
    for item in items:
        new = imperative_generic(item["prompt"])
        print(f"  {item['id']}: {new}")
        item["prompt"] = new
    dst.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    print(f"rubric: {len(items)} items -> {dst}")


def main() -> int:
    """Parse CLI knobs, convert the corpus (and optionally a rubric), and report."""
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default="input.txt")
    ap.add_argument("output", nargs="?", default="input_imperative.txt")
    ap.add_argument("--variants", type=int, default=1,
                    help="phrasings per flag pair (1-%d); >1 augments the data" % len(DEFAULT_TEMPLATES))
    ap.add_argument("--template", action="append", dest="templates", metavar="FMT",
                    help="custom prompt template (repeatable); fields {flag} {noun} {cmd} {os}")
    ap.add_argument("--context", choices=["base", "full"], default="base",
                    help="base: 'in grep'; full: keep the original command line 'in grep -rnIi'")
    ap.add_argument("--combined", choices=["split", "keep", "drop"], default="split",
                    help="combined-flag pairs: split per flag, keep (rewritten), or drop")
    ap.add_argument("--keep-summaries", action="store_true",
                    help="keep whole-command summary pairs (e.g. 'purpose of ss -tulpn')")
    ap.add_argument("--only-flags", action="store_true",
                    help="drop non-flag pairs (ports, event IDs, HTTP codes, ...)")
    ap.add_argument("--strip", action="append", default=[], metavar="PHRASE",
                    help="remove a phrase from every response, e.g. --strip ' read-only'")
    ap.add_argument("--shuffle", type=int, metavar="SEED", help="shuffle output order with this seed")
    ap.add_argument("--rubric-in", type=Path, help="also rewrite this eval rubric's prompts")
    ap.add_argument("--rubric-out", type=Path, help="destination for the rewritten rubric")
    ap.add_argument("--dry-run", action="store_true", help="print the log, write nothing")
    args = ap.parse_args()

    if args.templates:
        Knobs.templates = args.templates
    Knobs.variants = max(1, args.variants)
    Knobs.context = args.context
    Knobs.combined = args.combined
    Knobs.keep_summaries = args.keep_summaries
    Knobs.only_flags = args.only_flags
    Knobs.strip = args.strip

    src, dst = Path(args.input), Path(args.output)
    pairs = PAIR_RE.findall(src.read_text(encoding="utf-8-sig"))
    result, log = convert(pairs)
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(result)
    print("\n".join(log))
    leftovers = [p for p, _ in result if p.rstrip().endswith("?")]
    if leftovers:
        print("WARNING: question-form prompts remain:", *leftovers, sep="\n  ")
    if args.dry_run:
        print(f"\n[dry run] {len(pairs)} pairs in -> {len(result)} pairs out")
    else:
        dst.write_text(
            "\n".join(
                f"<USER_PROMPT>\n{p}\n</USER_PROMPT>\n<IDEAL_RESPONSE>\n{r}\n</IDEAL_RESPONSE>\n"
                for p, r in result
            ),
            encoding="utf-8",
        )
        print(f"\n{len(pairs)} pairs in -> {len(result)} pairs out: {dst}")
    if args.rubric_in:
        out = args.rubric_out or args.rubric_in.with_name(args.rubric_in.stem + "_imperative.json")
        if args.dry_run:
            for item in json.loads(args.rubric_in.read_text(encoding="utf-8-sig")):
                print(f"  {item['id']}: {imperative_generic(item['prompt'])}")
        else:
            convert_rubric(args.rubric_in, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
