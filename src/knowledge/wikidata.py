"""Wikidata SPARQL integration for entity relationship queries."""
import requests
from typing import Dict, List, Optional, Tuple
import time
import urllib.parse

WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"

# Cache for entity lookups (word -> entity ID)
_entity_cache: Dict[str, Optional[str]] = {}


def search_entity(word: str) -> Optional[str]:
    """Search Wikidata for an entity matching the word.

    Args:
        word: Word to search for

    Returns:
        Wikidata entity ID (e.g., "Q174" for blue) or None
    """
    if word in _entity_cache:
        return _entity_cache[word]

    # Use Wikidata's MediaWiki API for entity search
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": word,
        "language": "en",
        "format": "json",
        "limit": 1
    }

    try:
        headers = {"User-Agent": "SemanticLogicValidator/1.0 (https://github.com/example; contact@example.com)"}
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        results = data.get("search", [])
        if results:
            entity_id = results[0].get("id")
            _entity_cache[word] = entity_id
            return entity_id

        _entity_cache[word] = None
        return None

    except requests.RequestException as e:
        print(f"Wikidata search error: {e}")
        return None


def check_direct_connection(entity1: str, entity2: str) -> Tuple[bool, List[str]]:
    """Check if two entities are directly connected in Wikidata.

    Looks for any property connecting entity1 to entity2.
    """
    query = f"""
    SELECT ?prop ?propLabel WHERE {{
      wd:{entity1} ?p wd:{entity2} .
      ?prop wikibase:directClaim ?p .
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT 5
    """

    try:
        response = requests.get(
            WIKIDATA_ENDPOINT,
            params={"query": query, "format": "json"},
            headers={"User-Agent": "SemanticLogicValidator/1.0"},
            timeout=15
        )
        response.raise_for_status()
        data = response.json()

        bindings = data.get("results", {}).get("bindings", [])
        if bindings:
            properties = [b.get("propLabel", {}).get("value", "unknown") for b in bindings]
            return True, properties

        return False, []

    except requests.RequestException as e:
        print(f"Wikidata SPARQL error: {e}")
        return False, []


def check_shared_properties(entity1: str, entity2: str) -> Tuple[bool, float, List[str]]:
    """Check if two entities share common properties/classes.

    This helps detect semantic similarity even without direct links.
    """
    query = f"""
    SELECT ?class ?classLabel (COUNT(?class) as ?count) WHERE {{
      {{ wd:{entity1} wdt:P31 ?class . }}
      UNION
      {{ wd:{entity2} wdt:P31 ?class . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    GROUP BY ?class ?classLabel
    HAVING (COUNT(?class) > 1)
    LIMIT 5
    """

    try:
        response = requests.get(
            WIKIDATA_ENDPOINT,
            params={"query": query, "format": "json"},
            headers={"User-Agent": "SemanticLogicValidator/1.0"},
            timeout=15
        )
        response.raise_for_status()
        data = response.json()

        bindings = data.get("results", {}).get("bindings", [])
        if bindings:
            classes = [b.get("classLabel", {}).get("value", "unknown") for b in bindings]
            # Score based on number of shared classes
            score = min(len(bindings) * 0.3, 1.0)
            return True, score, classes

        return False, 0.0, []

    except requests.RequestException as e:
        print(f"Wikidata SPARQL error: {e}")
        return False, 0.0, []


def check_two_hop_connection(entity1: str, entity2: str) -> Tuple[bool, float]:
    """Check if two entities are connected within 2 hops.

    This catches indirect relationships like:
    sky -> color -> blue
    """
    query = f"""
    ASK {{
      wd:{entity1} ?p1 ?intermediate .
      ?intermediate ?p2 wd:{entity2} .
    }}
    """

    try:
        response = requests.get(
            WIKIDATA_ENDPOINT,
            params={"query": query, "format": "json"},
            headers={"User-Agent": "SemanticLogicValidator/1.0"},
            timeout=15
        )
        response.raise_for_status()
        data = response.json()

        connected = data.get("boolean", False)
        return connected, 0.5 if connected else 0.0

    except requests.RequestException as e:
        print(f"Wikidata SPARQL error: {e}")
        return False, 0.0


def check_wikidata_connection(word1: str, word2: str) -> Tuple[bool, float, str]:
    """Check semantic connection between two words using Wikidata.

    Returns:
        Tuple of (is_connected, score, relationship_description)
    """
    # Get entity IDs
    entity1 = search_entity(word1)
    entity2 = search_entity(word2)

    if not entity1 or not entity2:
        return False, 0.0, "entity not found"

    # Check direct connection
    direct, properties = check_direct_connection(entity1, entity2)
    if direct:
        return True, 1.0, f"direct: {', '.join(properties[:2])}"

    # Check reverse direction
    direct_rev, properties_rev = check_direct_connection(entity2, entity1)
    if direct_rev:
        return True, 1.0, f"direct: {', '.join(properties_rev[:2])}"

    # Check shared classes/properties
    shared, shared_score, classes = check_shared_properties(entity1, entity2)
    if shared and shared_score > 0.3:
        return True, shared_score, f"shared class: {', '.join(classes[:2])}"

    # Check two-hop connection
    two_hop, two_hop_score = check_two_hop_connection(entity1, entity2)
    if two_hop:
        return True, two_hop_score, "indirect (2-hop)"

    return False, 0.0, "no connection"


if __name__ == "__main__":
    # Test with sample word pairs
    test_pairs = [
        ("sky", "blue"),
        ("sky", "banana"),
        ("dog", "animal"),
        ("fish", "water"),
        ("car", "feeling"),
    ]

    print("Wikidata Connection Test\n" + "=" * 50)
    for word1, word2 in test_pairs:
        print(f"\n{word1} <-> {word2}")

        # First show entity lookup
        e1 = search_entity(word1)
        e2 = search_entity(word2)
        print(f"  Entities: {e1}, {e2}")

        connected, score, desc = check_wikidata_connection(word1, word2)
        status = "CONNECTED" if connected else "NOT CONNECTED"
        print(f"  {status} (score: {score:.3f}, {desc})")
        time.sleep(0.5)  # Rate limiting
