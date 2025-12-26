"""ConceptNet API integration for semantic relationship queries."""
import requests
from typing import Dict, List, Optional, Tuple
import time

CONCEPTNET_API = "http://api.conceptnet.io"

# Relationship weights - how strongly each relation indicates semantic connection
RELATION_WEIGHTS = {
    "/r/RelatedTo": 0.7,
    "/r/IsA": 1.0,
    "/r/HasProperty": 1.0,
    "/r/PartOf": 0.9,
    "/r/HasA": 0.9,
    "/r/UsedFor": 0.8,
    "/r/CapableOf": 0.8,
    "/r/AtLocation": 0.7,
    "/r/Causes": 0.8,
    "/r/HasSubevent": 0.7,
    "/r/HasPrerequisite": 0.7,
    "/r/DefinedAs": 1.0,
    "/r/Synonym": 1.0,
    "/r/Antonym": 0.3,  # Antonyms indicate connection but opposite meaning
    "/r/SimilarTo": 0.8,
    "/r/MadeOf": 0.9,
    "/r/ReceivesAction": 0.7,
}


def get_concept_uri(word: str, lang: str = "en") -> str:
    """Convert a word to ConceptNet URI format."""
    return f"/c/{lang}/{word.lower().replace(' ', '_')}"


def query_relationship(word1: str, word2: str) -> Dict:
    """Query ConceptNet for relationships between two words.

    Args:
        word1: First word
        word2: Second word

    Returns:
        Dict with relationship data and score
    """
    uri1 = get_concept_uri(word1)
    uri2 = get_concept_uri(word2)

    # Query for edges between the two concepts
    url = f"{CONCEPTNET_API}/query?node={uri1}&other={uri2}&limit=10"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        edges = data.get("edges", [])
        if not edges:
            return {"connected": False, "score": 0.0, "relations": []}

        # Calculate score based on relationships found
        relations = []
        total_score = 0.0

        for edge in edges:
            rel = edge.get("rel", {}).get("@id", "")
            weight = edge.get("weight", 1.0)
            rel_weight = RELATION_WEIGHTS.get(rel, 0.5)

            relations.append({
                "relation": rel,
                "weight": weight,
                "rel_weight": rel_weight
            })
            total_score += weight * rel_weight

        # Normalize score (cap at 1.0)
        final_score = min(total_score / len(edges), 1.0)

        return {
            "connected": True,
            "score": final_score,
            "relations": relations
        }

    except requests.RequestException as e:
        print(f"ConceptNet API error: {e}")
        return {"connected": False, "score": 0.0, "relations": [], "error": str(e)}


def get_related_concepts(word: str, limit: int = 10) -> List[Dict]:
    """Get concepts related to a word.

    Args:
        word: The word to look up
        limit: Maximum number of related concepts

    Returns:
        List of related concept data
    """
    uri = get_concept_uri(word)
    url = f"{CONCEPTNET_API}{uri}?limit={limit}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        related = []
        for edge in data.get("edges", []):
            # Get the other concept in the relationship
            start = edge.get("start", {}).get("label", "")
            end = edge.get("end", {}).get("label", "")
            other = end if start.lower() == word.lower() else start

            related.append({
                "concept": other,
                "relation": edge.get("rel", {}).get("@id", ""),
                "weight": edge.get("weight", 1.0)
            })

        return related

    except requests.RequestException as e:
        print(f"ConceptNet API error: {e}")
        return []


def check_pair_connection(word1: str, word2: str) -> Tuple[bool, float]:
    """Check if two words are semantically connected.

    Args:
        word1: First word
        word2: Second word

    Returns:
        Tuple of (is_connected, connection_score)
    """
    result = query_relationship(word1, word2)
    return result["connected"], result["score"]


if __name__ == "__main__":
    # Test with sample word pairs
    test_pairs = [
        ("sky", "blue"),      # Should be connected (HasProperty)
        ("sky", "banana"),    # Should NOT be connected
        ("dog", "animal"),    # Should be connected (IsA)
        ("fish", "water"),    # Should be connected (AtLocation)
        ("car", "feeling"),   # Should NOT be connected
    ]

    print("ConceptNet Relationship Test\n" + "=" * 50)
    for word1, word2 in test_pairs:
        connected, score = check_pair_connection(word1, word2)
        result = query_relationship(word1, word2)
        print(f"\n{word1} <-> {word2}")
        print(f"  Connected: {connected}, Score: {score:.3f}")
        if result["relations"]:
            for rel in result["relations"][:2]:
                print(f"  - {rel['relation']}: weight={rel['weight']:.2f}")
        time.sleep(0.3)  # Rate limiting
