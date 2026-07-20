"""Load and fill prompt templates from config/prompts.yaml."""

import yaml


def load_prompt_config(path: str = "config/prompts.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_system_prompts(
    prompt_config: dict, *, publication_year: int, total_pages: int
) -> dict:
    """Fill the two run-specific numbers into the client's verbatim prompt
    text (publication year, total page count) without touching any wording.
    Returns a new dict; does not mutate the loaded config in place.
    """
    substitutions = {
        "{{RUN_PUBLICATION_YEAR}}": str(publication_year),
        "{{RUN_TOTAL_PAGES_PADDED}}": f"{total_pages:03d}",
    }
    resolved = dict(prompt_config)
    for key in ("extraction_system_prompt", "disambiguation_system_prompt"):
        text = resolved[key]
        for token, value in substitutions.items():
            text = text.replace(token, value)
        resolved[key] = text
    return resolved


def _format_candidate(c: dict) -> str:
    chapter = c.get("Chapter") or "unknown chapter"
    init_year = c.get("Initiation Year")
    init_year = init_year if init_year is not None else "unknown initiation year"
    deceased = c.get("Deceased Date")
    deceased_str = f", deceased {deceased}" if deceased else ""
    return (
        f'id={c["iMIS Id"]} -> "{c["Derived Formatted Name"]}" '
        f"(chapter: {chapter}, initiated: {init_year}{deceased_str})"
    )


def format_name_candidates_block(observed_to_candidates: dict[str, list[dict]]) -> str:
    if not observed_to_candidates:
        return "(none needing disambiguation)"
    lines = []
    for observed, candidates in observed_to_candidates.items():
        candidate_strs = [_format_candidate(c) for c in candidates]
        lines.append(f'- "{observed}": {"; ".join(candidate_strs)}')
    return "\n".join(lines)


def format_chapter_candidates_block(observed_to_chapters: dict[str, list[str]]) -> str:
    if not observed_to_chapters:
        return "(none needing disambiguation)"
    lines = []
    for observed, chapters in observed_to_chapters.items():
        lines.append(f'- "{observed}": {"; ".join(chapters)}')
    return "\n".join(lines)


def build_extraction_prompt(
    prompt_config: dict,
    page_text: str,
    taxonomy: list[str],
    publication_year: int,
    page_order: int,
    total_pages: int,
    previous_page_title: str = "(none)",
) -> str:
    return prompt_config["extraction_user_template"].format(
        page_text=page_text,
        taxonomy_block=", ".join(taxonomy),
        publication_year=publication_year,
        page_order=page_order,
        total_pages=total_pages,
        previous_page_title=previous_page_title or "(none)",
    )


def build_disambiguation_prompt(
    prompt_config: dict,
    page_text: str,
    observed_to_candidates: dict[str, list[dict]],
    observed_to_chapters: dict[str, list[str]],
    publication_year: int,
    page_order: int,
    total_pages: int,
) -> str:
    return prompt_config["disambiguation_user_template"].format(
        page_text=page_text,
        name_candidates_block=format_name_candidates_block(observed_to_candidates),
        chapter_candidates_block=format_chapter_candidates_block(observed_to_chapters),
        publication_year=publication_year,
        page_order=page_order,
        total_pages=total_pages,
    )
