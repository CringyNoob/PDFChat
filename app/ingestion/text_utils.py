"""Shared text normalization, de-hyphenation, and section mapping utilities."""

import re

# Compound words in ML text that legitimately retain hyphens across line wraps.
HYPHENATED_COMPOUNDS = {
    "k-nn",
    "k-means",
    "k-means++",
    "k-fold",
    "one-hot",
    "mini-batch",
    "bias-variance",
    "cross-validation",
    "cross-entropy",
    "leave-one-out",
    "one-versus-rest",
    "soft-margin",
    "pre-pruning",
    "post-pruning",
    "self-supervised",
    "semi-supervised",
    "high-dimensional",
    "low-dimensional",
    "off-the-shelf",
    "add-one",
    "straight-line",
    "grid-like",
    "bell-shaped",
    "upside-down",
    "two-level",
    "two-class",
    "two-thirds",
    "two-dimensional",
    "three-class",
    "seventy-five",
    "least-squares",
    "multi-layer",
    "feed-forward",
    "non-negative",
    "non-convex",
    "non-linear",
    "general-purpose",
    "long-run",
    "long-term",
    "policy-gradient",
    "masked-word",
    "house-price",
    "medical-test",
    "well-calibrated",
    "well-built",
    "hand-written",
    "decision-tree",
    "tree-building",
    "size-weighted",
    "out-of-bag",
    "off-diagonal",
    "top-left",
    "per-feature",
    "per-word",
    "low-capacity",
    "high-capacity",
    "low-density",
    "distance-based",
    "variance-based",
    "deep-learning",
    "time-ordered",
    "held-out",
    "feature-importance",
    "example-based",
    "algorithm-centred",
    "assign-update",
    "back-propagation",
    "eigen-decomposition",
    "density-based",
    "expectation-maximisation",
    "e-mail",
    "e-mails",
    "yes/no",
}

CAPTION_RE = re.compile(r"^(Table|Figure)\s+((?:[1-9]|A)\.\d+\.\d+)\.\s+(.+)$")
SECTION_HEADING_RE = re.compile(r"^((?:[1-9]|A)\.\d+)\s+(.+)$")
CHAPTER_HEADING_RE = re.compile(r"^([1-9]|A)\s+(.+)$")


def normalize_whitespace(text: str) -> str:
    """Normalize soft hyphens, Unicode spaces, and excessive whitespace."""
    cleaned = text.replace("\u00ad", "").replace("\u200b", "").replace("\xa0", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def dehyphenate_lines(lines: list[str]) -> str:
    """Join wrapped lines while removing soft line-break hyphens cleanly."""
    if not lines:
        return ""
    merged = normalize_whitespace(lines[0])
    for raw_next in lines[1:]:
        nxt = normalize_whitespace(raw_next)
        if not nxt:
            continue
        if merged.endswith("-") and not merged.endswith(" -"):
            last_token = merged.split()[-1].lower()
            first_next = nxt.split()[0].lower().rstrip(".,;:)")
            candidate = last_token + first_next
            if candidate in HYPHENATED_COMPOUNDS:
                merged = merged + nxt
            else:
                merged = merged[:-1] + nxt
        else:
            merged = f"{merged} {nxt}"
    return normalize_whitespace(merged)


def dehyphenate_inline(text: str) -> str:
    """Remove PDF line-wrap hyphens inside an already-joined string."""
    def _replace(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        if f"{left}-{right}".lower() in HYPHENATED_COMPOUNDS:
            return f"{left}-{right}"
        return f"{left}{right}"

    cleaned = normalize_whitespace(text)
    return re.sub(r"\b([A-Za-z]{2,})-\s+([a-z]{2,})\b", _replace, cleaned)


def resolve_section_by_code(
    label_or_code: str,
    section_map: dict[str, str],
    fallback: str,
) -> str:
    """Resolve full section title (e.g. '7.1 Decision Trees') from a label like 'Figure 7.1.1'."""
    m = re.search(r"((?:[1-9]|A)\.\d+)(?:\.\d+)?", label_or_code)
    if m:
        sec_code = m.group(1)
        if sec_code in section_map:
            return section_map[sec_code]
    return fallback
