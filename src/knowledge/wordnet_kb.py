"""WordNet-based semantic relationship module (local, no API required)."""
from nltk.corpus import wordnet as wn
from typing import List, Tuple, Set, Optional
from itertools import product


def get_synsets(word: str) -> List:
    """Get all synsets (meanings) for a word."""
    return wn.synsets(word)


def get_all_hypernyms(synset, depth: int = 3) -> Set:
    """Get all hypernyms (parent concepts) up to a certain depth."""
    hypernyms = set()
    current_level = {synset}

    for _ in range(depth):
        next_level = set()
        for syn in current_level:
            for hyper in syn.hypernyms():
                if hyper not in hypernyms:
                    hypernyms.add(hyper)
                    next_level.add(hyper)
        current_level = next_level

    return hypernyms


def check_is_a_relationship(word1: str, word2: str) -> Tuple[bool, float]:
    """Check if word1 is-a word2 (or vice versa) via hypernym chains.

    Example: dog is-a animal -> True
    """
    synsets1 = get_synsets(word1)
    synsets2 = get_synsets(word2)

    if not synsets1 or not synsets2:
        return False, 0.0

    # Check both directions
    for syn1, syn2 in product(synsets1, synsets2):
        # Check if syn2 is a hypernym of syn1
        hypernyms1 = get_all_hypernyms(syn1, depth=5)
        if syn2 in hypernyms1:
            return True, 1.0

        # Check if syn1 is a hypernym of syn2
        hypernyms2 = get_all_hypernyms(syn2, depth=5)
        if syn1 in hypernyms2:
            return True, 1.0

    return False, 0.0


def get_path_similarity(word1: str, word2: str) -> float:
    """Calculate path similarity between two words (0-1 scale).

    Based on shortest path between synsets in the hypernym tree.
    """
    synsets1 = get_synsets(word1)
    synsets2 = get_synsets(word2)

    if not synsets1 or not synsets2:
        return 0.0

    max_sim = 0.0
    for syn1, syn2 in product(synsets1, synsets2):
        sim = syn1.path_similarity(syn2)
        if sim and sim > max_sim:
            max_sim = sim

    return max_sim


def get_wup_similarity(word1: str, word2: str) -> float:
    """Wu-Palmer similarity based on depth in taxonomy.

    More reliable than path similarity for many cases.
    """
    synsets1 = get_synsets(word1)
    synsets2 = get_synsets(word2)

    if not synsets1 or not synsets2:
        return 0.0

    max_sim = 0.0
    for syn1, syn2 in product(synsets1, synsets2):
        sim = syn1.wup_similarity(syn2)
        if sim and sim > max_sim:
            max_sim = sim

    return max_sim


def check_antonym_relationship(word1: str, word2: str) -> bool:
    """Check if two words are antonyms (opposites).

    Example: hot <-> cold, wet <-> dry
    """
    synsets1 = get_synsets(word1)
    synsets2 = get_synsets(word2)

    if not synsets1 or not synsets2:
        return False

    # Get all antonyms of word1
    antonyms1 = set()
    for syn in synsets1:
        for lemma in syn.lemmas():
            for antonym in lemma.antonyms():
                antonyms1.add(antonym.name().lower())

    # Check if word2 is an antonym
    if word2.lower() in antonyms1:
        return True

    # Check reverse direction
    antonyms2 = set()
    for syn in synsets2:
        for lemma in syn.lemmas():
            for antonym in lemma.antonyms():
                antonyms2.add(antonym.name().lower())

    return word1.lower() in antonyms2


def check_semantic_connection(word1: str, word2: str) -> Tuple[bool, float, str]:
    """Check if two words are semantically connected using WordNet.

    Returns:
        Tuple of (is_connected, score, relationship_type)
    """
    # First check for antonym relationship (contradiction)
    if check_antonym_relationship(word1, word2):
        return False, -0.5, "antonym"  # Negative score for contradictions

    # Check for direct is-a relationship
    is_a, score = check_is_a_relationship(word1, word2)
    if is_a:
        return True, score, "is-a"

    # Check similarities
    wup_sim = get_wup_similarity(word1, word2)
    path_sim = get_path_similarity(word1, word2)

    # Combine similarities (weighted average)
    combined_sim = (wup_sim * 0.6 + path_sim * 0.4)

    if combined_sim > 0.3:
        return True, combined_sim, "similar"

    return False, combined_sim, "unrelated"


def get_word_definitions(word: str) -> List[str]:
    """Get all definitions of a word."""
    return [syn.definition() for syn in get_synsets(word)]


def get_related_words(word: str) -> List[str]:
    """Get words related through various WordNet relationships."""
    related = set()
    for syn in get_synsets(word):
        # Hypernyms (parent concepts)
        for hyper in syn.hypernyms():
            related.update(lemma.name() for lemma in hyper.lemmas())
        # Hyponyms (child concepts)
        for hypo in syn.hyponyms():
            related.update(lemma.name() for lemma in hypo.lemmas())
        # Synonyms
        related.update(lemma.name() for lemma in syn.lemmas())

    related.discard(word)
    return list(related)[:10]


if __name__ == "__main__":
    # Test with sample word pairs
    test_pairs = [
        ("sky", "blue"),      # Related (color of sky)
        ("sky", "banana"),    # Not related
        ("dog", "animal"),    # Is-a relationship
        ("fish", "water"),    # Related (lives in)
        ("car", "feeling"),   # Not related
        ("sun", "light"),     # Related
        ("snow", "cold"),     # Related
        ("tree", "wheel"),    # Not related
    ]

    print("WordNet Semantic Connection Test\n" + "=" * 50)
    for word1, word2 in test_pairs:
        connected, score, rel_type = check_semantic_connection(word1, word2)
        status = "CONNECTED" if connected else "NOT CONNECTED"
        print(f"\n{word1} <-> {word2}")
        print(f"  {status} (score: {score:.3f}, type: {rel_type})")
