"""
Fact Database for storing known factual relationships.

This module addresses the limitation that WordNet and word vectors capture
semantic relatedness but not factual truth. For example:
- "Christmas is in December" is TRUE but words may not seem related
- "Christmas is in summer" is FALSE (in Northern Hemisphere) but words seem related

The fact database stores explicit factual relationships that override
the default semantic similarity scoring.
"""
from typing import Dict, Tuple, Optional


# Fact types and their logical implications
FACT_TYPES = {
    "occurs_in": True,      # X occurs in Y (Christmas occurs in December)
    "is_property_of": True, # X is a property of Y (blue is property of sky)
    "is_made_of": True,     # X is made of Y (sun is made of gas)
    "requires": True,       # X requires Y (plants require sunlight)
    "contradicts": False,   # X contradicts Y (hot contradicts cold)
    "cannot_be": False,     # X cannot be Y (sky cannot be banana)
}


class FactDatabase:
    """Database of factual knowledge for semantic validation."""

    def __init__(self):
        self.facts: Dict[Tuple[str, str], Dict] = {}
        self._load_default_facts()

    def _load_default_facts(self):
        """Load a set of common-sense facts."""
        # Format: (subject, object, fact_type, is_true)

        # Calendar/temporal facts
        self.add_fact("christmas", "december", "occurs_in", True)
        self.add_fact("christmas", "winter", "occurs_in", True)
        self.add_fact("christmas", "summer", "occurs_in", False)
        self.add_fact("christmas", "july", "occurs_in", False)
        self.add_fact("halloween", "october", "occurs_in", True)
        self.add_fact("halloween", "march", "occurs_in", False)
        self.add_fact("thanksgiving", "november", "occurs_in", True)
        self.add_fact("thanksgiving", "july", "occurs_in", False)
        self.add_fact("year", "january", "occurs_in", True)  # new year

        # Season facts
        self.add_fact("winter", "cold", "is_property_of", True)
        self.add_fact("summer", "warm", "is_property_of", True)
        self.add_fact("summer", "hot", "is_property_of", True)

        # Color/property facts
        self.add_fact("sky", "blue", "is_property_of", True)
        self.add_fact("grass", "green", "is_property_of", True)
        self.add_fact("snow", "white", "is_property_of", True)
        self.add_fact("snow", "cold", "is_property_of", True)
        self.add_fact("fire", "hot", "is_property_of", True)
        self.add_fact("ice", "cold", "is_property_of", True)
        self.add_fact("sun", "hot", "is_property_of", True)
        self.add_fact("water", "wet", "is_property_of", True)
        self.add_fact("mountain", "tall", "is_property_of", True)
        self.add_fact("banana", "yellow", "is_property_of", True)
        self.add_fact("orange", "orange", "is_property_of", True)
        self.add_fact("lemon", "sour", "is_property_of", True)
        self.add_fact("lemon", "yellow", "is_property_of", True)
        self.add_fact("sugar", "sweet", "is_property_of", True)
        self.add_fact("ocean", "salty", "is_property_of", True)
        self.add_fact("desert", "dry", "is_property_of", True)
        self.add_fact("elephant", "large", "is_property_of", True)
        self.add_fact("ant", "small", "is_property_of", True)
        self.add_fact("glass", "transparent", "is_property_of", True)
        self.add_fact("rock", "solid", "is_property_of", True)
        self.add_fact("earth", "round", "is_property_of", True)
        self.add_fact("earth", "flat", "is_property_of", False)

        # Composition facts
        self.add_fact("sun", "gas", "is_made_of", True)
        self.add_fact("sun", "ice", "is_made_of", False)
        self.add_fact("book", "page", "contains", True)

        # Requirement facts
        self.add_fact("plant", "sunlight", "requires", True)
        self.add_fact("flower", "sunlight", "requires", True)
        self.add_fact("human", "oxygen", "requires", True)
        self.add_fact("fish", "water", "requires", True)
        self.add_fact("baby", "milk", "requires", True)

        # Category facts
        self.add_fact("dog", "animal", "is_a", True)
        self.add_fact("dog", "vegetable", "is_a", False)
        self.add_fact("cat", "animal", "is_a", True)
        self.add_fact("bird", "animal", "is_a", True)
        self.add_fact("fish", "animal", "is_a", True)
        self.add_fact("elephant", "mammal", "is_a", True)
        self.add_fact("elephant", "insect", "is_a", False)
        self.add_fact("bread", "food", "is_a", True)
        self.add_fact("cow", "animal", "is_a", True)

        # Action capability facts
        self.add_fact("bird", "fly", "can", True)
        self.add_fact("fish", "swim", "can", True)
        self.add_fact("dog", "bark", "can", True)
        self.add_fact("dog", "meow", "can", False)
        self.add_fact("cat", "bark", "can", False)
        self.add_fact("cat", "meow", "can", True)
        self.add_fact("lion", "roar", "can", True)
        self.add_fact("lion", "chirp", "can", False)
        self.add_fact("snake", "slither", "can", True)
        self.add_fact("snakes", "slither", "can", True)  # plural form
        self.add_fact("snake", "gallop", "can", False)
        self.add_fact("cow", "milk", "produces", True)
        self.add_fact("airplane", "fly", "can", True)
        self.add_fact("submarine", "underwater", "can", True)

        # Location facts
        self.add_fact("fish", "water", "lives_in", True)
        self.add_fact("fish", "cloud", "lives_in", False)
        self.add_fact("penguin", "antarctica", "lives_in", True)
        self.add_fact("penguin", "volcano", "lives_in", False)
        self.add_fact("sun", "east", "rises_in", True)
        self.add_fact("sun", "north", "rises_in", False)

        # Contradiction facts (things that cannot go together)
        self.add_fact("hot", "cold", "contradicts", True)
        self.add_fact("wet", "dry", "contradicts", True)
        self.add_fact("fire", "frozen", "contradicts", True)
        self.add_fact("fire", "cold", "contradicts", True)
        self.add_fact("ice", "hot", "contradicts", True)
        self.add_fact("water", "dry", "contradicts", True)
        self.add_fact("sweet", "sour", "contradicts", True)
        self.add_fact("sweet", "salty", "contradicts", True)
        self.add_fact("transparent", "opaque", "contradicts", True)
        self.add_fact("solid", "liquid", "contradicts", True)
        self.add_fact("round", "flat", "contradicts", True)

        # Body part facts
        self.add_fact("bird", "feather", "has", True)
        self.add_fact("bird", "scale", "has", False)
        self.add_fact("cat", "fur", "has", True)
        self.add_fact("fish", "scale", "has", True)

        # Additional action facts
        self.add_fact("sun", "light", "provides", True)
        self.add_fact("star", "shine", "can", True)
        self.add_fact("teacher", "educate", "can", True)
        self.add_fact("teacher", "student", "educates", True)
        self.add_fact("computer", "data", "processes", True)
        self.add_fact("computer", "process", "can", True)
        self.add_fact("bicycle", "wheel", "has", True)
        self.add_fact("bicycle", "wing", "has", False)
        self.add_fact("submarine", "fly", "can", False)
        self.add_fact("submarine", "space", "goes_to", False)
        self.add_fact("human", "rock", "breathes", False)
        self.add_fact("flower", "bark", "can", False)

        # More property contradictions
        self.add_fact("lemon", "sweet", "is_property_of", False)
        self.add_fact("winter", "hot", "is_property_of", False)
        self.add_fact("winter", "hottest", "is_property_of", False)

    def add_fact(self, subject: str, obj: str, fact_type: str, is_true: bool):
        """Add a fact to the database.

        Args:
            subject: The subject of the fact (e.g., "christmas")
            obj: The object of the fact (e.g., "december")
            fact_type: Type of relationship
            is_true: Whether this fact is true or false
        """
        key = (subject.lower(), obj.lower())
        self.facts[key] = {
            "type": fact_type,
            "is_true": is_true
        }
        # Also add reverse lookup for some relationship types
        if fact_type in ["is_property_of", "contradicts"]:
            reverse_key = (obj.lower(), subject.lower())
            self.facts[reverse_key] = {
                "type": fact_type,
                "is_true": is_true
            }

    def _get_singular(self, word: str) -> str:
        """Simple singularization for common English plurals."""
        word = word.lower()
        if word.endswith('ies'):
            return word[:-3] + 'y'  # babies -> baby
        elif word.endswith('es'):
            return word[:-2]  # boxes -> box
        elif word.endswith('s') and not word.endswith('ss'):
            return word[:-1]  # dogs -> dog
        return word

    def check_fact(self, word1: str, word2: str) -> Optional[Dict]:
        """Check if there's a known fact about two words.

        Returns:
            Dict with fact info or None if no fact found
        """
        w1 = word1.lower()
        w2 = word2.lower()

        # Try original forms
        key = (w1, w2)
        if key in self.facts:
            return self.facts[key]

        # Try reverse order
        reverse_key = (w2, w1)
        if reverse_key in self.facts:
            return self.facts[reverse_key]

        # Try singular forms
        w1_sing = self._get_singular(w1)
        w2_sing = self._get_singular(w2)

        for k1, k2 in [(w1_sing, w2), (w1, w2_sing), (w1_sing, w2_sing)]:
            key = (k1, k2)
            if key in self.facts:
                return self.facts[key]
            reverse_key = (k2, k1)
            if reverse_key in self.facts:
                return self.facts[reverse_key]

        return None

    def get_fact_score(self, word1: str, word2: str) -> Tuple[bool, float, str]:
        """Get a score based on factual knowledge.

        Returns:
            Tuple of (has_fact, score, description)
            - score is 1.0 for true compatible facts
            - score is -1.0 for contradictory facts or false claims
            - score is 0.0 if no fact found
        """
        fact = self.check_fact(word1, word2)

        if fact is None:
            return False, 0.0, "no fact"

        fact_type = fact["type"]
        is_true = fact["is_true"]

        # For "contradicts" type: if is_true=True, it means words ARE contradictory
        # This should return NEGATIVE score (illogical to combine them)
        if fact_type == "contradicts":
            if is_true:
                return True, -1.0, f"contradiction: {word1} contradicts {word2}"
            else:
                return True, 1.0, f"compatible: {word1} compatible with {word2}"

        # For other fact types: is_true=True means the relationship holds (logical)
        if is_true:
            return True, 1.0, f"fact: {fact_type}"
        else:
            return True, -1.0, f"false: {fact_type}"


# Global instance
_fact_db = None


def get_fact_database() -> FactDatabase:
    """Get or create the global fact database."""
    global _fact_db
    if _fact_db is None:
        _fact_db = FactDatabase()
    return _fact_db


def check_factual_connection(word1: str, word2: str) -> Tuple[bool, float, str]:
    """Check factual connection between two words.

    Returns:
        Tuple of (has_fact, score, description)
    """
    db = get_fact_database()
    return db.get_fact_score(word1, word2)


if __name__ == "__main__":
    # Test the fact database
    test_pairs = [
        ("christmas", "december"),
        ("christmas", "summer"),
        ("sky", "blue"),
        ("sky", "banana"),
        ("fire", "hot"),
        ("fire", "cold"),
        ("dog", "animal"),
        ("dog", "vegetable"),
        ("cat", "bark"),
        ("cat", "meow"),
    ]

    print("Fact Database Test")
    print("=" * 50)
    db = get_fact_database()

    for w1, w2 in test_pairs:
        has_fact, score, desc = db.get_fact_score(w1, w2)
        status = "TRUE" if score > 0 else "FALSE" if score < 0 else "UNKNOWN"
        print(f"{w1:12} + {w2:12}: {status:8} ({desc})")
