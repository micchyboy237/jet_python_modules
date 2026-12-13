import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
from jet.adapters.turftopic.missav.services import (
    get_missav_video_records_by_code,
    get_missav_videos_by_code,
)

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Query missav videos (Qdrant) by code and save results."
    )
    parser.add_argument(
        "-c",
        "--code",
        nargs="+",
        default=None,
        help="Video codes to filter by (e.g. hodv aldn). Omit to return all.",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=None,
        help="Maximum number of records to return.",
    )
    parser.add_argument(
        "--include-embeddings",
        action="store_true",
        help="Also fetch embeddings (saved as .npy).",
    )
    args = parser.parse_args()

    if args.include_embeddings:
        video_ids, embeddings = get_missav_videos_by_code(
            code=args.code, limit=args.limit, include_embeddings=True
        )
        (OUTPUT_DIR / "video_ids.json").write_text(
            json.dumps(video_ids, indent=2), encoding="utf-8"
        )
        np.save(OUTPUT_DIR / "embeddings.npy", embeddings)
        print(f"Saved {len(video_ids)} video_ids -> {OUTPUT_DIR / 'video_ids.json'}")
        print(f"Saved embeddings {embeddings.shape} -> {OUTPUT_DIR / 'embeddings.npy'}")
    else:
        video_ids = get_missav_videos_by_code(code=args.code, limit=args.limit)
        (OUTPUT_DIR / "video_ids.json").write_text(
            json.dumps(video_ids, indent=2), encoding="utf-8"
        )
        print(f"Saved {len(video_ids)} video_ids -> {OUTPUT_DIR / 'video_ids.json'}")

    # Also dump full records for convenience
    records = get_missav_video_records_by_code(code=args.code, limit=args.limit)
    records_payload = [asdict(r) for r in records]
    for r in records_payload:
        # numpy arrays are not JSON-serializable
        if isinstance(r.get("embedding"), np.ndarray):
            r["embedding"] = r["embedding"].tolist()
    (OUTPUT_DIR / "records.json").write_text(
        json.dumps(records_payload, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records_payload)} records -> {OUTPUT_DIR / 'records.json'}")


if __name__ == "__main__":
    main()
