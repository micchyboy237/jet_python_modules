from jet.adapters.turftopic.missav import get_missav_video_records_by_code


def get_corpus(code: str = "emas") -> list[str]:
    corpus = [
        f"{v.title}\n{v.details}" for v in get_missav_video_records_by_code(code=[code])
    ]
    return corpus
