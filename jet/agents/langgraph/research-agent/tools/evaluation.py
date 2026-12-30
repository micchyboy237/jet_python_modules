from typing import Dict

def evaluate_source_quality(source: Dict) -> float:
    """
    Heuristic to score source quality (0-1).
    Prioritizes .edu, .gov, and known authoritative domains.
    """
    url = source.get("url", "").lower()
    domain = source.get("domain", "").lower()

    score = 0.5  # Base score

    if ".edu" in url:
        score += 0.3
    elif ".gov" in url:
        score += 0.3
    elif "wikipedia.org" in url:
        score += 0.1
    elif "medium.com" in url or "blog." in url:
        score -= 0.1  # Penalize personal blogs slightly unless authoritative

    # Cap at 1.0
    return min(max(score, 0.0), 1.0)

def filter_low_quality_sources(results: List[Dict], threshold: float = 0.6) -> List[Dict]:
    """Remove sources below quality threshold"""
    return [r for r in results if evaluate_source_quality(r) >= threshold]
