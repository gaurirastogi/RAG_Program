"""Hyperparameter tuning for the semantic logic validator."""
from typing import Dict, List, Tuple
import numpy as np
from src.data_loader import load_training_data, load_validation_data
from src.pipeline import SemanticLogicPipeline


def find_optimal_threshold(
    training_data: List[Dict],
    thresholds: List[float] = None,
    use_wikidata: bool = False
) -> Tuple[float, Dict]:
    """Find the optimal threshold by testing on training data.

    Args:
        training_data: Training samples with 'sentence' and 'label' keys
        thresholds: List of thresholds to test
        use_wikidata: Whether to use Wikidata in scoring

    Returns:
        Tuple of (best_threshold, results_dict)
    """
    if thresholds is None:
        thresholds = [i * 0.01 for i in range(1, 51)]  # 0.01 to 0.50

    results = []
    best_accuracy = 0
    best_threshold = 0.1

    for threshold in thresholds:
        pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata, threshold=threshold)
        eval_result = pipeline.evaluate(training_data)

        results.append({
            "threshold": threshold,
            "accuracy": eval_result["accuracy"],
            "precision": eval_result["precision"],
            "recall": eval_result["recall"],
            "f1_score": eval_result["f1_score"]
        })

        if eval_result["accuracy"] > best_accuracy:
            best_accuracy = eval_result["accuracy"]
            best_threshold = threshold

    return best_threshold, {
        "best_threshold": best_threshold,
        "best_accuracy": best_accuracy,
        "all_results": results
    }


def grid_search_params(
    training_data: List[Dict],
    use_wikidata: bool = False
) -> Dict:
    """Grid search over key parameters.

    Returns:
        Dict with optimal parameters
    """
    # First find optimal threshold
    best_threshold, threshold_results = find_optimal_threshold(
        training_data,
        use_wikidata=use_wikidata
    )

    return {
        "optimal_threshold": best_threshold,
        "threshold_accuracy": threshold_results["best_accuracy"],
        "threshold_results": threshold_results
    }


def run_tuning(verbose: bool = True) -> Dict:
    """Run hyperparameter tuning.

    Returns:
        Dict with optimal parameters and validation results
    """
    training_data = load_training_data()
    validation_data = load_validation_data()

    if verbose:
        print("=" * 60)
        print("HYPERPARAMETER TUNING")
        print("=" * 60)
        print(f"\nTraining samples: {len(training_data)}")
        print(f"Validation samples: {len(validation_data)}")

    # Find optimal threshold on training data
    if verbose:
        print("\nSearching for optimal threshold...")

    best_threshold, results = find_optimal_threshold(training_data)

    if verbose:
        print(f"\nOptimal threshold: {best_threshold:.3f}")
        print(f"Training accuracy at optimal: {results['best_accuracy']:.1%}")

        # Show accuracy at different thresholds
        print("\nThreshold vs Accuracy (sample):")
        for r in results["all_results"][::5]:  # Every 5th result
            print(f"  {r['threshold']:.2f}: {r['accuracy']:.1%}")

    # Evaluate on validation set with optimal threshold
    if verbose:
        print("\n" + "=" * 60)
        print("VALIDATION WITH OPTIMAL THRESHOLD")
        print("=" * 60)

    pipeline = SemanticLogicPipeline(threshold=best_threshold)
    val_results = pipeline.evaluate(validation_data)

    if verbose:
        print(f"\nValidation Results:")
        print(f"  Accuracy: {val_results['accuracy']:.1%}")
        print(f"  Precision: {val_results['precision']:.1%}")
        print(f"  Recall: {val_results['recall']:.1%}")
        print(f"  F1 Score: {val_results['f1_score']:.1%}")

        print("\nMisclassified on validation:")
        for pred in val_results["predictions"]:
            if not pred["correct"]:
                print(f"  [{pred['actual']}] {pred['sentence']}")
                print(f"    -> Predicted: {pred['predicted']} (score: {pred['score']:.3f})")

    return {
        "optimal_threshold": best_threshold,
        "training_accuracy": results["best_accuracy"],
        "validation_results": val_results
    }


if __name__ == "__main__":
    tuning_results = run_tuning()
