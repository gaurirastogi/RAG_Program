#!/usr/bin/env python3
"""
RAG Semantic Logic Validator
============================

A system that determines if sentences are logically coherent by checking
semantic relationships between keywords using multiple knowledge bases:
- WordNet (taxonomic relationships)
- Word Vectors (distributional semantics)
- Wikidata (factual relationships)

Usage:
    python main.py                    # Run evaluation on training/validation sets
    python main.py --interactive      # Interactive mode for testing sentences
    python main.py --tune             # Run hyperparameter tuning
    python main.py --sentence "..."   # Classify a single sentence
"""

import argparse
import sys
sys.path.insert(0, '.')

from src.pipeline import SemanticLogicPipeline, run_evaluation
from src.tuner import run_tuning


def interactive_mode():
    """Run interactive mode for testing sentences."""
    print("=" * 60)
    print("Semantic Logic Validator - Interactive Mode")
    print("=" * 60)
    print("Enter sentences to classify. Type 'quit' to exit.\n")

    pipeline = SemanticLogicPipeline(use_wikidata=False)

    while True:
        try:
            sentence = input("Sentence: ").strip()
            if sentence.lower() in ('quit', 'exit', 'q'):
                break
            if not sentence:
                continue

            label, score = pipeline.classify(sentence)
            print(f"  -> {label.upper()} (score: {score:.3f})")
            print()

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except EOFError:
            break


def classify_sentence(sentence: str, use_wikidata: bool = False):
    """Classify a single sentence."""
    pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata)
    label, score = pipeline.classify(sentence)

    print(f"Sentence: {sentence}")
    print(f"Classification: {label.upper()}")
    print(f"Score: {score:.3f}")

    # Show detailed breakdown
    result = pipeline.scorer.score_sentence(sentence)
    print(f"\nKeywords: {result['keywords']}")
    print("\nPair Analysis:")
    for pair in result['pair_scores']:
        wn = pair['wordnet']
        vec = pair['vectors']
        print(f"  {pair['word1']} <-> {pair['word2']}:")
        print(f"    WordNet: {wn['adjusted_score']:.3f} ({wn['type']})")
        print(f"    Vectors: {vec['score']:.3f}")
        print(f"    Combined: {pair['combined_score']:.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Semantic Logic Validator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive mode'
    )

    parser.add_argument(
        '--tune', '-t',
        action='store_true',
        help='Run hyperparameter tuning'
    )

    parser.add_argument(
        '--sentence', '-s',
        type=str,
        help='Classify a single sentence'
    )

    parser.add_argument(
        '--wikidata', '-w',
        action='store_true',
        help='Use Wikidata for additional coverage (slower)'
    )

    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    elif args.tune:
        run_tuning()
    elif args.sentence:
        classify_sentence(args.sentence, use_wikidata=args.wikidata)
    else:
        # Default: run evaluation
        print("Running evaluation on training and validation sets...\n")
        run_evaluation(use_wikidata=args.wikidata)


if __name__ == "__main__":
    main()
