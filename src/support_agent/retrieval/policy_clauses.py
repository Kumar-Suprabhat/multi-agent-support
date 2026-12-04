"""Splits the policy document into clauses, the unit that is indexed and cited."""

import logging
import re

from pydantic import BaseModel

logger = logging.getLogger(__name__)

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
BLANK_LINE_PATTERN = re.compile(r"\n\s*\n")
NON_SLUG_CHARACTERS_PATTERN = re.compile(r"[^a-z0-9]+")
LIST_ITEM_PREFIX = "- "
SECTION_SEPARATOR = " > "
# The document's title says nothing about any clause, so it stays out of the section path.
TITLE_HEADING_LEVEL = 1
DEFAULT_SECTION_NAME = "General rules"
# The sections that apply to every conversation, whatever the request. They stay in the action
# agent's prompt in C1 and C2: retrieval only surfaces a rule when something asks for it, and
# questions about a request never ask about authentication or confirmation. Design v3 adds
# Domain basic: it describes the data model, so it is never a per-request rule, yet without it
# C2's agent looked up product variants in 62% of item-change tasks against C0's 93%, and passed
# 1 of 23 when it did not (report/RESULTS_TECHNICAL.md, C2 v1 and design iteration).
ALWAYS_APPLICABLE_SECTIONS = (
    DEFAULT_SECTION_NAME,
    "Domain basic",
    "Domain basic > User",
    "Domain basic > Product",
    "Domain basic > Order",
    "Generic action rules",
)
# Design v2's sections, kept so its prompt can be rebuilt exactly as a control.
DESIGN_V2_ALWAYS_APPLICABLE_SECTIONS = (DEFAULT_SECTION_NAME, "Generic action rules")


class RetrievalError(Exception):
    """Policy retrieval could not be set up or could not answer."""


class PolicyClause(BaseModel):
    """One citable rule from the policy document."""

    clause_id: str
    section: str
    text: str

    @property
    def searchable_text(self) -> str:
        """The clause with its section, so a query can match the section's words too."""
        return f"{self.section}: {self.text}"


def _build_slug(text: str) -> str:
    """Turn a heading into a lowercase, hyphenated ID."""
    return NON_SLUG_CHARACTERS_PATTERN.sub("-", text.lower()).strip("-")


def _is_list_block(block: str) -> bool:
    """Return whether every line of a block is a list item."""
    return all(line.startswith(LIST_ITEM_PREFIX) for line in block.splitlines())


def _merge_lists_into_their_introductions(blocks: list[str]) -> list[str]:
    """Attach each list to the sentence before it, which a list makes no sense without."""
    merged_blocks: list[str] = []
    for block in blocks:
        if merged_blocks and _is_list_block(block):
            merged_blocks[-1] = f"{merged_blocks[-1]}\n{block}"
        else:
            merged_blocks.append(block)
    return merged_blocks


def split_policy_into_clauses(policy_text: str) -> list[PolicyClause]:
    """Split a Markdown policy into one clause per paragraph, keeping its section path.

    Args:
        policy_text: The policy document.

    Returns:
        The clauses in document order, with IDs such as `modify-payment-2` that stay the same
        until the document changes.
    """
    clauses: list[PolicyClause] = []
    headings_by_level: dict[int, str] = {}
    pending_lines: list[str] = []

    def flush_pending_section() -> None:
        """Turn the lines collected under the current heading into clauses."""
        section_text = "\n".join(pending_lines).strip()
        pending_lines.clear()
        if not section_text:
            return
        blocks = [block.strip() for block in BLANK_LINE_PATTERN.split(section_text)]
        section_headings = [
            heading
            for level, heading in sorted(headings_by_level.items())
            if level > TITLE_HEADING_LEVEL
        ]
        section = SECTION_SEPARATOR.join(section_headings) or DEFAULT_SECTION_NAME
        slug = _build_slug(section_headings[-1] if section_headings else DEFAULT_SECTION_NAME)
        for position, block in enumerate(_merge_lists_into_their_introductions(blocks), start=1):
            clauses.append(
                PolicyClause(clause_id=f"{slug}-{position}", section=section, text=block)
            )

    for line in policy_text.splitlines():
        heading_match = HEADING_PATTERN.match(line)
        if heading_match is None:
            pending_lines.append(line)
            continue
        flush_pending_section()
        heading_level = len(heading_match.group(1))
        headings_by_level = {
            level: heading for level, heading in headings_by_level.items() if level < heading_level
        }
        headings_by_level[heading_level] = heading_match.group(2)
    flush_pending_section()
    return clauses


def extract_always_applicable_rules(
    policy_text: str, sections: tuple[str, ...] = ALWAYS_APPLICABLE_SECTIONS
) -> str:
    """Return the policy sections that apply to every conversation, as Markdown.

    Args:
        policy_text: The policy document.
        sections: Which sections to keep, in order; design v3's by default.

    Returns:
        Each of `sections` under its heading, with its clauses in order.

    Raises:
        RetrievalError: One of those sections is missing, so the policy no longer has the
            structure the split relies on.
    """
    clauses = split_policy_into_clauses(policy_text)
    rendered_sections = []
    for section in sections:
        section_texts = [clause.text for clause in clauses if clause.section == section]
        if not section_texts:
            logger.error("extract_always_applicable_rules | section missing section=%s", section)
            raise RetrievalError(f"The policy has no '{section}' section.")
        rendered_sections.append(f"## {section}\n\n" + "\n\n".join(section_texts))
    return "\n\n".join(rendered_sections)
