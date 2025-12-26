"""Main pipeline for semantic logic validation."""
from typing import Dict, List, Tuple
from src.data_loader import load_training_data, load_validation_data
from src.scorer import SentenceScorer, create_scorer


class SemanticLogicPipeline:
    """End-to-end pipeline for classifying sentences as logical or illogical."""

    def __init__(self, use_wikidata: bool = False, threshold: float = None):
        """Initialize the pipeline.

        Args:
            use_wikidata: Whether to use Wikidata (slower but may improve coverage)
            threshold: Custom classification threshold (None uses default)
        """
        if threshold is not None:
            self.scorer = create_scorer(use_wikidata=use_wikidata, threshold=threshold)
        else:
            self.scorer = create_scorer(use_wikidata=use_wikidata)
        self.use_wikidata = use_wikidata

    def classify(self, sentence: str) -> Tuple[str, float]:
        """Classify a single sentence.

        Returns:
            Tuple of (label, score)
        """
        return self.scorer.classify(sentence)

    def classify_batch(self, sentences: List[str]) -> List[Dict]:
        """Classify multiple sentences.

        Returns:
            List of dicts with sentence, prediction, and score
        """
        results = []
        for sentence in sentences:
            label, score = self.classify(sentence)
            results.append({
                "sentence": sentence,
                "prediction": label,
                "score": score
            })
        return results

    def evaluate(self, data: List[Dict]) -> Dict:
        """Evaluate the pipeline on labeled data.

        Args:
            data: List of dicts with 'sentence' and 'label' keys

        Returns:
            Dict with evaluation metrics
        """
        correct = 0
        total = len(data)
        predictions = []

        # Track per-class metrics
        true_positives = 0  # Predicted logical, actually logical
        false_positives = 0  # Predicted logical, actually illogical
        true_negatives = 0  # Predicted illogical, actually illogical
        false_negatives = 0  # Predicted illogical, actually logical

        for item in data:
            sentence = item["sentence"]
            actual = item["label"]
            predicted, score = self.classify(sentence)

            is_correct = predicted == actual
            if is_correct:
                correct += 1

            # Update confusion matrix
            if predicted == "logical" and actual == "logical":
                true_positives += 1
            elif predicted == "logical" and actual == "illogical":
                false_positives += 1
            elif predicted == "illogical" and actual == "illogical":
                true_negatives += 1
            else:  # predicted illogical, actual logical
                false_negatives += 1

            predictions.append({
                "sentence": sentence,
                "actual": actual,
                "predicted": predicted,
                "score": score,
                "correct": is_correct
            })

        # Calculate metrics
        accuracy = correct / total if total > 0 else 0
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "correct": correct,
            "total": total,
            "confusion_matrix": {
                "true_positives": true_positives,
                "false_positives": false_positives,
                "true_negatives": true_negatives,
                "false_negatives": false_negatives
            },
            "predictions": predictions
        }


def run_evaluation(use_wikidata: bool = False, verbose: bool = True) -> Dict:
    """Run evaluation on training and validation sets.

    Returns:
        Dict with training and validation results
    """
    pipeline = SemanticLogicPipeline(use_wikidata=use_wikidata)

    # Load data
    training_data = load_training_data()
    validation_data = load_validation_data()

    if verbose:
        print(f"Loaded {len(training_data)} training samples")
        print(f"Loaded {len(validation_data)} validation samples")
        print(f"Using Wikidata: {use_wikidata}")
        print("=" * 60)

    # Evaluate on training set
    if verbose:
        print("\nTraining Set Evaluation:")
    train_results = pipeline.evaluate(training_data)
    if verbose:
        print(f"  Accuracy: {train_results['accuracy']:.1%}")
        print(f"  Precision: {train_results['precision']:.1%}")
        print(f"  Recall: {train_results['recall']:.1%}")
        print(f"  F1 Score: {train_results['f1_score']:.1%}")

    # Evaluate on validation set
    if verbose:
        print("\nValidation Set Evaluation:")
    val_results = pipeline.evaluate(validation_data)
    if verbose:
        print(f"  Accuracy: {val_results['accuracy']:.1%}")
        print(f"  Precision: {val_results['precision']:.1%}")
        print(f"  Recall: {val_results['recall']:.1%}")
        print(f"  F1 Score: {val_results['f1_score']:.1%}")

    # Show errors if verbose
    if verbose:
        print("\n" + "=" * 60)
        print("Misclassified Examples:")
        for pred in train_results["predictions"] + val_results["predictions"]:
            if not pred["correct"]:
                print(f"  [{pred['actual']}] {pred['sentence']}")
                print(f"    -> Predicted: {pred['predicted']} (score: {pred['score']:.3f})")

    return {
        "training": train_results,
        "validation": val_results
    }


if __name__ == "__main__":
    results = run_evaluation(use_wikidata=False)
