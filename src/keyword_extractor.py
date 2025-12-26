"""Keyword extraction module using spaCy."""
import spacy
from typing import List, Tuple

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Parts of speech to extract (content words)
CONTENT_POS = {"NOUN", "VERB", "ADJ", "PROPN"}

# Common verbs to skip (they don't carry semantic meaning for our purpose)
SKIP_LEMMAS = {"be", "is", "are", "was", "were", "have", "has", "had", "do", "does", "did"}


def extract_keywords(sentence: str) -> List[str]:
    """Extract meaningful keywords from a sentence.

    Args:
        sentence: Input sentence

    Returns:
        List of lemmatized keywords (nouns, verbs, adjectives)
    """
    # Lowercase the sentence to improve lemmatization
    # (avoids treating sentence-initial words as proper nouns)
    doc = nlp(sentence.lower())
    keywords = []

    for token in doc:
        # Skip stop words, punctuation, and non-content words
        if token.is_stop or token.is_punct or token.is_space:
            continue

        # Only include content words
        if token.pos_ not in CONTENT_POS:
            continue

        # Skip common linking verbs
        if token.lemma_.lower() in SKIP_LEMMAS:
            continue

        # Use lemmatized form for better matching
        keywords.append(token.lemma_.lower())

    return keywords


def extract_keyword_pairs(sentence: str) -> List[Tuple[str, str]]:
    """Extract all unique pairs of keywords from a sentence.

    Args:
        sentence: Input sentence

    Returns:
        List of keyword pairs (for checking relationships)
    """
    keywords = extract_keywords(sentence)
    pairs = []

    for i in range(len(keywords)):
        for j in range(i + 1, len(keywords)):
            pairs.append((keywords[i], keywords[j]))

    return pairs


if __name__ == "__main__":
    # Test with sample sentences
    test_sentences = [
        "The sky is blue.",
        "The sky is a banana.",
        "Dogs are animals.",
        "Fish live in water.",
        "Cars have feelings.",
    ]

    print("Keyword Extraction Test\n" + "=" * 40)
    for sentence in test_sentences:
        keywords = extract_keywords(sentence)
        pairs = extract_keyword_pairs(sentence)
        print(f"\nSentence: {sentence}")
        print(f"Keywords: {keywords}")
        print(f"Pairs: {pairs}")
