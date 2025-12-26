"""Data loader for training and validation datasets."""
import json
from pathlib import Path
from typing import List, Dict


def load_dataset(file_path: str) -> List[Dict]:
    """Load a JSON dataset from file.

    Args:
        file_path: Path to the JSON file

    Returns:
        List of dictionaries with 'sentence' and 'label' keys
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


def get_data_dir() -> Path:
    """Get the data directory path."""
    return Path(__file__).parent.parent / "data"


def load_training_data() -> List[Dict]:
    """Load the training dataset."""
    return load_dataset(get_data_dir() / "training.json")


def load_validation_data() -> List[Dict]:
    """Load the validation dataset."""
    return load_dataset(get_data_dir() / "validation.json")


if __name__ == "__main__":
    # Quick test
    training = load_training_data()
    validation = load_validation_data()

    print(f"Training samples: {len(training)}")
    print(f"Validation samples: {len(validation)}")
    print(f"\nSample training data:")
    for item in training[:3]:
        print(f"  {item['sentence']} -> {item['label']}")
