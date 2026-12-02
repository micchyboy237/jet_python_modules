from jet.adapters.turftopic.missav import get_missav_videos_by_code


def get_corpus(code: str = "ugss") -> list[str]:
    corpus = get_missav_videos_by_code(code=[code])
    return corpus
