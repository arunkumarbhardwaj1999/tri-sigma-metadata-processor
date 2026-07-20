"""Entry point. Usage:
    python main.py                    # full run with OpenAI calls
    python main.py --dry-run          # skip OpenAI calls, just show candidate extraction
    python main.py --limit 5          # only process the first N pages (with AI)
    python main.py --year 1961        # issue-specific publication year (required for filtering)
"""

import argparse

from dotenv import load_dotenv

from src.pipeline import run_pipeline

if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="skip OpenAI calls")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N pages")
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Issue-specific publication year (overrides config/batch control)",
    )
    args = parser.parse_args()

    output_path = run_pipeline(
        config_path=args.config,
        use_ai=not args.dry_run,
        page_limit=args.limit,
        publication_year_override=args.year,
    )
    print(f"Done. Output written to: {output_path}")
