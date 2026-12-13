import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from jet.adapters.turftopic.missav.services_pg import (
    get_missav_video_records_by_code,
    get_missav_videos_by_code,
)

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Query missav videos (Postgres) by code and save results."
    )
    parser.add_argument(
        "-c",
        "--code",
        nargs="+",
        default=None,
        help="Video codes to filter by (e.g. ssni ssis snis). Defaults to ssni ssis snis.",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=None,
        help="Maximum number of grouped rows to return.",
    )
    parser.add_argument(
        "--include-embeddings",
        action="store_true",
        help="Also fetch embeddings (saved as .npy).",
    )
    args = parser.parse_args()

    if args.include_embeddings:
        texts, embeddings = get_missav_videos_by_code(
            code=args.code, limit=args.limit, include_embeddings=True
        )
        (OUTPUT_DIR / "texts.json").write_text(
            json.dumps(texts, indent=2), encoding="utf-8"
        )
        np.save(OUTPUT_DIR / "embeddings.npy", embeddings)
        print(f"Saved {len(texts)} texts -> {OUTPUT_DIR / 'texts.json'}")
        print(f"Saved embeddings {embeddings.shape} -> {OUTPUT_DIR / 'embeddings.npy'}")
    else:
        texts = get_missav_videos_by_code(code=args.code, limit=args.limit)
        (OUTPUT_DIR / "texts.json").write_text(
            json.dumps(texts, indent=2), encoding="utf-8"
        )
        print(f"Saved {len(texts)} texts -> {OUTPUT_DIR / 'texts.json'}")

    # Also dump full records for convenience
    records = get_missav_video_records_by_code(code=args.code, limit=args.limit)
    (OUTPUT_DIR / "records.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} records -> {OUTPUT_DIR / 'records.json'}")


if __name__ == "__main__":
    main()
