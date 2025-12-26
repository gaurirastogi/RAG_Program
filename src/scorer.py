"""Scoring engine that combines multiple knowledge sources to evaluate sentence logic."""
from typing import Dict, List, Tuple
from src.keyword_extractor import extract_keywords, extract_keyword_pairs
from src.knowledge.wordnet_kb import check_semantic_connection as wordnet_check
from src.knowledge.wikidata import check_wikidata_connection
from src.knowledge.word_vectors import get_word_vector_similarity
from src.knowledge.fact_database import check_factual_connection


# Weights for combining knowledge sources (when no fact is found)
WORDNET_WEIGHT = 0.6  # WordNet is reliable for is-a relations
VECTOR_WEIGHT = 0.2   # Word vectors capture distributional semantics
WIKIDATA_WEIGHT = 0.2  # Wikidata adds coverage for named entities/facts

# Fact database weight (overrides other sources when a fact exists)
FACT_WEIGHT = 1.0  # Facts are the most reliable source

# Classification threshold (optimized via tuning)
LOGIC_THRESHOLD = 0.16  # Sentences scoring above this are "logical"

# Relationship type weights (is-a relationships are more definitive)
RELATIONSHIP_TYPE_WEIGHTS = {
    "is-a": 1.0,       # Direct taxonomic relationship (very strong signal)
    "similar": 0.3,    # Similarity without direct relationship (weak signal, often false positive)
    "unrelated": 0.0,  # No relationship found
    "antonym": -1.0,   # Contradictory relationship (strong negative signal)
}


class SentenceScorer:
    """Scores sentences for logical coherence using multiple knowledge bases."""

    def __init__(self, use_wikidata: bool = True, threshold: float = LOGIC_THRESHOLD):
        """Initialize the scorer.

        Args:
            use_wikidata: Whether to use Wikidata (slower but adds coverage)
            threshold: Score threshold for classifying as logical
        """
        self.use_wikidata = use_wikidata
        self.threshold = threshold

    def score_pair(self, word1: str, word2: str) -> Dict:
        """Score the semantic connection between two words.

        Returns:
            Dict with scores from each knowledge source and combined score
        """
        result = {
            "word1": word1,
            "word2": word2,
            "fact": {"has_fact": False, "score": 0.0, "type": ""},
            "wordnet": {"connected": False, "score": 0.0, "type": ""},
            "vectors": {"score": 0.0},
            "wikidata": {"connected": False, "score": 0.0, "type": ""},
            "combined_score": 0.0
        }

        # FIRST: Check the fact database (highest priority)
        has_fact, fact_score, fact_type = check_factual_connection(word1, word2)
        result["fact"] = {
            "has_fact": has_fact,
            "score": fact_score,
            "type": fact_type
        }

        # If we have a known fact, use it directly (facts override semantic similarity)
        if has_fact:
            result["combined_score"] = fact_score
            return result

        # Otherwise, fall back to semantic analysis
        # Query WordNet
        wn_connected, wn_score, wn_type = wordnet_check(word1, word2)

        # Apply relationship type weight (is-a is stronger than just similar)
        type_weight = RELATIONSHIP_TYPE_WEIGHTS.get(wn_type, 0.5)
        adjusted_wn_score = wn_score * type_weight

        result["wordnet"] = {
            "connected": wn_connected,
            "score": wn_score,
            "adjusted_score": adjusted_wn_score,
            "type": wn_type
        }

        # Get word vector similarity
        vector_sim = get_word_vector_similarity(word1, word2)
        result["vectors"] = {"score": vector_sim}

        # Query Wikidata if enabled
        if self.use_wikidata:
            wd_connected, wd_score, wd_type = check_wikidata_connection(word1, word2)
            result["wikidata"] = {
                "connected": wd_connected,
                "score": wd_score,
                "type": wd_type
            }
            # Combine all scores
            result["combined_score"] = (
                adjusted_wn_score * WORDNET_WEIGHT +
                vector_sim * VECTOR_WEIGHT +
                wd_score * WIKIDATA_WEIGHT
            )
        else:
            # Without Wikidata, redistribute weight to WordNet and vectors
            result["combined_score"] = (
                adjusted_wn_score * 0.7 +
                vector_sim * 0.3
            )

        return result

    def score_sentence(self, sentence: str) -> Dict:
        """Score a complete sentence for logical coherence.

        Returns:
            Dict with overall score, pair scores, and classification
        """
        keywords = extract_keywords(sentence)
        pairs = extract_keyword_pairs(sentence)

        result = {
            "sentence": sentence,
            "keywords": keywords,
            "pair_scores": [],
            "total_score": 0.0,
            "is_logical": False,
            "confidence": 0.0
        }

        if not pairs:
            # No pairs to check - can't determine logic
            result["is_logical"] = True  # Default to logical for single-word sentences
            result["confidence"] = 0.5
            return result

        # Score each pair
        scores = []
        has_fact = False
        has_negative_fact = False
        fact_score = 0.0

        for word1, word2 in pairs:
            pair_result = self.score_pair(word1, word2)
            result["pair_scores"].append(pair_result)
            scores.append(pair_result["combined_score"])

            # Track fact-based scores (they should dominate)
            if pair_result["fact"]["has_fact"]:
                has_fact = True
                if pair_result["fact"]["score"] > 0:
                    fact_score = max(fact_score, pair_result["fact"]["score"])
                elif pair_result["fact"]["score"] < 0:
                    has_negative_fact = True

        # Calculate aggregate score
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)

        # If we have a negative fact (contradiction), that takes priority
        if has_negative_fact:
            final_score = min_score  # Use the negative score
        # If we have a positive fact, boost the score significantly
        elif has_fact and fact_score > 0:
            # Use max of avg and a boosted score
            final_score = max(avg_score, 0.5 + fact_score * 0.3)
        else:
            # No facts - use penalty logic for mixed sentences
            score_range = max_score - min_score
            has_unrelated_pair = min_score < 0.05

            if len(scores) >= 2 and score_range > 0.5 and has_unrelated_pair:
                # High variance with unrelated pairs = likely illogical
                final_score = avg_score * 0.3
            else:
                final_score = avg_score

        result["total_score"] = final_score
        result["avg_score"] = avg_score
        result["min_score"] = min_score
        result["max_score"] = max_score

        # Classify based on threshold
        result["is_logical"] = final_score >= self.threshold
        result["confidence"] = abs(final_score - self.threshold) / self.threshold

        return result

    def classify(self, sentence: str) -> Tuple[str, float]:
        """Classify a sentence as logical or illogical.

        Returns:
            Tuple of (classification, confidence)
        """
        result = self.score_sentence(sentence)
        label = "logical" if result["is_logical"] else "illogical"
        return label, result["total_score"]


def create_scorer(use_wikidata: bool = True, threshold: float = LOGIC_THRESHOLD) -> SentenceScorer:
    """Factory function to create a scorer."""
    return SentenceScorer(use_wikidata=use_wikidata, threshold=threshold)


if __name__ == "__main__":
    # Test with sample sentences
    test_sentences = [
        ("The sky is blue.", "logical"),
        ("The sky is a banana.", "illogical"),
        ("Dogs are animals.", "logical"),
        ("Dogs are vegetables.", "illogical"),
        ("Fish live in water.", "logical"),
        ("Cars have feelings.", "illogical"),
    ]

    print("Sentence Scoring Test\n" + "=" * 60)

    # Test without Wikidata first (faster)
    scorer = create_scorer(use_wikidata=False)

    correct = 0
    for sentence, expected in test_sentences:
        predicted, score = scorer.classify(sentence)
        is_correct = predicted == expected
        correct += is_correct
        status = "OK" if is_correct else "WRONG"
        print(f"\n[{status}] {sentence}")
        print(f"  Expected: {expected}, Predicted: {predicted}, Score: {score:.3f}")

    accuracy = correct / len(test_sentences)
    print(f"\n{'=' * 60}")
    print(f"Accuracy (WordNet only): {accuracy:.1%} ({correct}/{len(test_sentences)})")
