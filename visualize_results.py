import argparse

from src.utils.data_loader import load_results
from src.utils.visualization import visualization


def parse_args():
    """
    Parses command-line arguments for the visualization script.
    """
    parser = argparse.ArgumentParser(
        description='Visualize ARC prediction results and compare against ground truth.'
    )

    parser.add_argument(
        'result_filename',
        type=str,
        help='The filename (e.g., "arc_results.json") containing the model\'s predictions and ground truth.'
    )

    parser.add_argument(
        '--save',
        action='store_true',
        dest='is_save',
        help='If set, the generated visualization will be saved to a file instead of only being displayed.'
    )

    return parser.parse_args()


def main():
    args = parse_args()

    results = load_results(args.result_filename)
    visualization(results, args.is_save)


if __name__ == '__main__':
    main()
