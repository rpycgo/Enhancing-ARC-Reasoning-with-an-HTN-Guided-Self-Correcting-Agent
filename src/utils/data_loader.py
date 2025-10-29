import os
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Union, List


def load_file(file_name: str, folder: str) -> Dict[str, Any]:
    """
    Loads a JSON file from a specific subfolder within the project's './data' directory.

    This function constructs the file path using the provided folder name and file name,
    then opens and loads the JSON content.

    Args:
        file_name: The name of the JSON file to load (e.g., 'arc-agi_training_challenges.json').
        folder: The name of the subfolder within './data' where the file resides (e.g., 'training', 'evaluation').

    Returns:
        Dict[str, Any]: The loaded data as a Python dictionary.

    Raises:
        FileNotFoundError: If the constructed path does not point to an existing file.
        json.JSONDecodeError: If the file exists but contains malformed JSON data.
    """
    base_path = f'./data/{folder}/'
    path = os.path.join(base_path, file_name)
    with open(path, 'r') as file:
        return json.load(file)


def load_arc_data(folder) -> Dict[str, Any]:
    """Loads ARC Challenge and Solution files from the specified base path."""
    return {
        'train_challenges': load_file('arc-agi_training_challenges.json', folder),
        'train_solutions': load_file('arc-agi_training_solutions.json', folder),
        'evaluation_challenges': load_file('arc-agi_evaluation_challenges.json', folder),
        'evaluation_solutions': load_file('arc-agi_evaluation_solutions.json', folder),
        'test_challenges': load_file('arc-agi_test_challenges.json', folder)
    }


def load_results(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Loads a pickle file from the specified path and returns its contents.

    Args:
        file_path: The path to the pickle file (string or Path object).

    Returns:
        The loaded object (e.g., dictionary, list, etc.).

    Raises:
        FileNotFoundError: If the file does not exist at the specified path.
        pickle.PickleError: If the file content is not a valid pickle format.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f'Pickle file not found at: {path.resolve()}')

    try:
        with open(path, 'rb') as file:
            data = pickle.load(file)

            return data
    except pickle.PickleError as error:
        print(f'Error loading pickle file {path.name}: Invalid pickle format.')

        raise error
    except Exception as error:
        print(f'An unexpected error occurred while reading {path.name}.')

        raise error
