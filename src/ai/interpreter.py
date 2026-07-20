"""Call OpenAI in two phases:
1) extract visible metadata/names/chapters from the page image+OCR
2) disambiguate only ambiguous authority candidates

The full member list is never sent to the model.
"""

import base64

from openai import OpenAI

from src.ai.client import call_with_retry
from src.ai.prompts import build_disambiguation_prompt, build_extraction_prompt
from src.ai.schemas import PageDisambiguation, PageExtraction


def _user_content(text: str, page_image_png: bytes | None) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": text}]
    if page_image_png is not None:
        b64 = base64.b64encode(page_image_png).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64}",
                    "detail": "high",
                },
            }
        )
    return content


def _parse(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_content: list[dict],
    schema,
    usage_tracker=None,
    page_order: int | None = None,
    call_type: str = "",
):
    def _call():
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": schema,
        }
        # Reasoning / newer GPT-5 models often reject temperature.
        if not model.startswith(("o1", "o3", "o4", "gpt-5")):
            kwargs["temperature"] = 0
        # gpt-5.5-pro and some Pro models use the Responses API path via parse;
        # if temperature is still rejected, retry without it.
        try:
            response = client.chat.completions.parse(**kwargs)
        except Exception as e:
            if "temperature" in str(e).lower() and "temperature" in kwargs:
                del kwargs["temperature"]
                response = client.chat.completions.parse(**kwargs)
            else:
                raise
        if usage_tracker is not None:
            usage_tracker.record(
                page_order=page_order,
                call_type=call_type,
                model=model,
                usage=getattr(response, "usage", None),
            )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError(f"Model response did not parse against {schema.__name__}")
        return parsed

    return _call


def extract_page(
    client: OpenAI,
    model: str,
    prompt_config: dict,
    page_text: str,
    taxonomy: list[str],
    publication_year: int,
    page_order: int,
    total_pages: int,
    page_image_png: bytes | None = None,
    max_retries: int = 3,
    previous_page_title: str = "(none)",
    usage_tracker=None,
) -> PageExtraction:
    system_prompt = prompt_config["extraction_system_prompt"]
    user_prompt = build_extraction_prompt(
        prompt_config,
        page_text,
        taxonomy,
        publication_year,
        page_order,
        total_pages,
        previous_page_title,
    )
    return call_with_retry(
        _parse(
            client,
            model,
            system_prompt,
            _user_content(user_prompt, page_image_png),
            PageExtraction,
            usage_tracker=usage_tracker,
            page_order=page_order,
            call_type="extract",
        ),
        max_retries=max_retries,
    )


def disambiguate_page(
    client: OpenAI,
    model: str,
    prompt_config: dict,
    page_text: str,
    observed_to_candidates: dict[str, list[dict]],
    observed_to_chapters: dict[str, list[str]],
    publication_year: int,
    page_order: int,
    total_pages: int,
    page_image_png: bytes | None = None,
    max_retries: int = 3,
    usage_tracker=None,
) -> PageDisambiguation:
    system_prompt = prompt_config["disambiguation_system_prompt"]
    user_prompt = build_disambiguation_prompt(
        prompt_config,
        page_text,
        observed_to_candidates,
        observed_to_chapters,
        publication_year,
        page_order,
        total_pages,
    )
    return call_with_retry(
        _parse(
            client,
            model,
            system_prompt,
            _user_content(user_prompt, page_image_png),
            PageDisambiguation,
            usage_tracker=usage_tracker,
            page_order=page_order,
            call_type="disambiguate",
        ),
        max_retries=max_retries,
    )
