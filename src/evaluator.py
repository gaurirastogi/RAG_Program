"""Evaluation utilities for the semantic logic validator."""
from typing import Dict, List, Tuple
from src.pipeline import SemanticLogicPipeline
from src.data_loader import load_training_data, load_validation_data


def get_accuracy(data: List[Dict] = None, use_wikidata: bool = False) -> Dict:
    """Get accuracy metrics on data.

    Args:
        data: List of dicts with 'sentence' and 'label' keys.
              If None, uses validation data.
        use_wikidata: Whether to use Wikidata

    Returns:
        Dict with accuracy metrics
    """
    if data is None:
        data = load_validation_data()

    pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata)
    results = pipeline.evaluate(data)

    return {
        "accuracy": results["accuracy"],
        "precision": results["precision"],
        "recall": results["recall"],
        "f1_score": results["f1_score"],
        "correct": results["correct"],
        "total": results["total"]
    }


def test_sentences(sentences: List[Tuple[str, str]], use_wikidata: bool = False) -> Dict:
    """Test a list of sentences and get accuracy.

    Args:
        sentences: List of (sentence, expected_label) tuples
                  where expected_label is 'logical' or 'illogical'
        use_wikidata: Whether to use Wikidata

    Returns:
        Dict with accuracy and per-sentence results
    """
    data = [{"sentence": s, "label": l} for s, l in sentences]
    pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata)
    results = pipeline.evaluate(data)

    return {
        "accuracy": results["accuracy"],
        "correct": results["correct"],
        "total": results["total"],
        "predictions": results["predictions"]
    }


def print_accuracy_report(use_wikidata: bool = False):
    """Print a formatted accuracy report."""
    train_data = load_training_data()
    val_data = load_validation_data()

    pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata)

    train_results = pipeline.evaluate(train_data)
    val_results = pipeline.evaluate(val_data)

    print("=" * 50)
    print("MODEL ACCURACY REPORT")
    print("=" * 50)
    print(f"\nTraining Set ({len(train_data)} samples):")
    print(f"  Accuracy:  {train_results['accuracy']:.1%}")
    print(f"  Precision: {train_results['precision']:.1%}")
    print(f"  Recall:    {train_results['recall']:.1%}")
    print(f"  F1 Score:  {train_results['f1_score']:.1%}")

    print(f"\nValidation Set ({len(val_data)} samples):")
    print(f"  Accuracy:  {val_results['accuracy']:.1%}")
    print(f"  Precision: {val_results['precision']:.1%}")
    print(f"  Recall:    {val_results['recall']:.1%}")
    print(f"  F1 Score:  {val_results['f1_score']:.1%}")
    print("=" * 50)


if __name__ == "__main__":
    print_accuracy_report()
