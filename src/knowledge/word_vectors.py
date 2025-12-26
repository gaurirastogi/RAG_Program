"""Word vector similarity using spaCy word embeddings."""
import spacy
from typing import Tuple

# Load spaCy model with word vectors
# Note: en_core_web_sm has limited vectors, en_core_web_md/lg would be better
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    # Fall back to small model
    nlp = spacy.load("en_core_web_sm")


def get_word_vector_similarity(word1: str, word2: str) -> float:
    """Calculate cosine similarity between word vectors.

    This captures semantic relatedness based on co-occurrence patterns.

    Args:
        word1: First word
        word2: Second word

    Returns:
        Cosine similarity score (0-1)
    """
    doc1 = nlp(word1)
    doc2 = nlp(word2)

    # Get vectors for the words
    if not doc1.has_vector or not doc2.has_vector:
        return 0.0

    # spaCy's similarity is cosine similarity
    similarity = doc1.similarity(doc2)

    # Clamp to 0-1 range
    return max(0.0, min(1.0, similarity))


def check_vector_connection(word1: str, word2: str, threshold: float = 0.5) -> Tuple[bool, float]:
    """Check if two words are semantically related using word vectors.

    Args:
        word1: First word
        word2: Second word
        threshold: Similarity threshold for "connected"

    Returns:
        Tuple of (is_connected, similarity_score)
    """
    similarity = get_word_vector_similarity(word1, word2)
    return similarity >= threshold, similarity


if __name__ == "__main__":
    # Test with sample word pairs
    test_pairs = [
        ("sky", "blue"),
        ("sky", "banana"),
        ("dog", "animal"),
        ("fish", "water"),
        ("car", "feeling"),
        ("fire", "hot"),
        ("fire", "cold"),
        ("water", "wet"),
        ("water", "dry"),
        ("flower", "sunlight"),
        ("mountain", "tall"),
    ]

    print("Word Vector Similarity Test")
    print("=" * 50)
    for word1, word2 in test_pairs:
        sim = get_word_vector_similarity(word1, word2)
        connected = "RELATED" if sim > 0.4 else "NOT RELATED"
        print(f"{word1:12} <-> {word2:12}: {sim:.3f} ({connected})")
