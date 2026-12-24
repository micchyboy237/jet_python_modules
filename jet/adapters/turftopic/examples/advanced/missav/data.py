from jet.adapters.turftopic.missav import get_missav_video_records_by_code


def get_corpus(code: str = "emas", limit: int | None = None) -> list[str]:
    videos = get_missav_video_records_by_code(code, limit=limit)
    corpus = [f"{v.title}\n{v.details or ''}".strip() for v in videos]
    return corpus
