"""
scrub_corpus.py
---------------
Extracts <USER_PROMPT> / <IDEAL_RESPONSE> pairs from a raw combined corpus,
strips outside headers/prose, replaces raw IPv4 literals with <TARGET_IP>,
deduplicates identical prompts, and writes a clean LoRain Workbench dataset.

Reads data/raw_v1_v5.txt and writes data/v1_v5_clean.txt. The source is never
modified. Prompts are deduplicated case- and whitespace-insensitively, and the
first occurrence wins.

CAUTION: the IPv4 scrub replaces *every* dotted quad, including teaching facts
such as 127.0.0.1 and 0.0.0.0. Run it on raw captures that may contain real
addresses, not on a corpus that teaches IP constants. Otherwise call
clean_corpus(..., scrub_ips=False).
"""

from pathlib import Path
import re


PAIR_PATTERN = re.compile(
    r"<USER_PROMPT>\s*(.*?)\s*</USER_PROMPT>\s*<IDEAL_RESPONSE>\s*(.*?)\s*</IDEAL_RESPONSE>",
    re.DOTALL,
)

IPV4_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def scrub_text(text: str, scrub_ips: bool = True) -> str:
    """Replaces raw IPv4 literals with <TARGET_IP> when enabled."""
    if not scrub_ips:
        return text
    return IPV4_PATTERN.sub("<TARGET_IP>", text)


def clean_corpus(input_path: Path, output_path: Path, scrub_ips: bool = True) -> None:
    """Parses, deduplicates, scrubs, and writes clean tagged training pairs."""
    raw_text = input_path.read_text(encoding="utf-8")
    matches = PAIR_PATTERN.findall(raw_text)

    seen_prompts = set()
    clean_blocks = []
    duplicate_count = 0

    for raw_prompt, raw_response in matches:
        prompt = scrub_text(raw_prompt.strip(), scrub_ips=scrub_ips)
        response = scrub_text(raw_response.strip(), scrub_ips=scrub_ips)

        if not prompt or not response:
            continue

        norm_key = " ".join(prompt.lower().split())
        if norm_key in seen_prompts:
            duplicate_count += 1
            continue

        seen_prompts.add(norm_key)
        clean_blocks.append(
            f"<USER_PROMPT>\n{prompt}\n</USER_PROMPT>\n"
            f"<IDEAL_RESPONSE>\n{response}\n</IDEAL_RESPONSE>"
        )

    output_path.write_text("\n\n".join(clean_blocks) + "\n", encoding="utf-8")
    print(f"Extracted unique pairs : {len(clean_blocks)}")
    print(f"Removed duplicates     : {duplicate_count}")
    print(f"Saved clean corpus to  : {output_path}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    src = base_dir / "data" / "raw_v1_v5.txt"
    dst = base_dir / "data" / "v1_v5_clean.txt"
    clean_corpus(src, dst, scrub_ips=True)