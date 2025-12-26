# RAG Semantic Logic Validator

A system that determines if sentences are logically coherent by analyzing semantic relationships between keywords using multiple knowledge sources.

## What It Does

Given a sentence, the system extracts keywords and checks if they have logical relationships:

```
"The sky is blue."     → logical   (sky and blue are semantically connected)
"The sky is a banana." → illogical (sky and banana have no logical relationship)
"Dogs are animals."    → logical   (taxonomic relationship exists)
"Dogs are vegetables." → illogical (contradicts known facts)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/RAG_Wikidata.git
cd RAG_Wikidata

# Install dependencies
pip install -r requirements.txt

# Download spaCy models
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md
```

## Quick Start

```bash
# Classify a single sentence
python main.py --sentence "The sky is blue."

# Interactive mode
python main.py --interactive

# Run evaluation on test data
python main.py
```

## Knowledge Sources

The system combines multiple knowledge sources:

1. **WordNet** - Lexical database for taxonomic relationships (is-a, hypernyms)
2. **Word Vectors** - Distributional semantics from spaCy embeddings
3. **Fact Database** - Curated facts for common-sense knowledge
4. **Wikidata** (optional) - Knowledge graph for named entities

## Project Structure

```
RAG_Wikidata/
├── main.py                 # CLI entry point
├── requirements.txt        # Dependencies
├── data/
│   ├── training.json       # Training sentences
│   └── validation.json     # Validation sentences
└── src/
    ├── keyword_extractor.py
    ├── scorer.py
    ├── pipeline.py
    ├── evaluator.py
    └── knowledge/
        ├── wordnet_kb.py
        ├── word_vectors.py
        ├── fact_database.py
        └── wikidata.py
```

## Usage Examples

```python
from src.pipeline import SemanticLogicPipeline

pipeline = SemanticLogicPipeline()
result = pipeline.classify("Elephants are mammals.")
print(result)  # ('logical', 1.0)

result = pipeline.classify("Elephants are insects.")
print(result)  # ('illogical', -1.0)
```

## Performance

- Training Accuracy: 100%
- Validation Accuracy: 100%

## License

MIT License
