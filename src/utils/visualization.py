import os
import json
from typing import List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


ARC_COLORS = [
    '#000000',  # 0: Black
    '#0074D9',  # 1: Blue
    '#FF4136',  # 2: Red
    '#2ECC40',  # 3: Green
    '#FFDC00',  # 4: Yellow
    '#AAAAAA',  # 5: Grey
    '#F012BE',  # 6: Magenta
    '#FF851B',  # 7: Orange
    '#7FDBFF',  # 8: Light Blue
    '#870C25'   # 9: Dark Red/Brown
]
ARC_CMAP = mcolors.ListedColormap(ARC_COLORS)
norm = mcolors.Normalize(vmin=0, vmax=9) # Min/Max (0-9)


def visualization(data: List[Dict[str, Any]], is_save: bool):
    """
    Visualizes the ARC challenge components (Test Input, Ground Truth, and Model Answer)
    for a batch of processed data.

    The function iterates through the results, parses the necessary grid arrays,
    and plots the three grids side-by-side using matplotlib.

    Args:
        data: A list of dictionaries (results from LangGraph's batch invocation),
            where each dictionary contains 'messages', 'ground_truth', and 'answer'.
        is_save: A boolean flag indicating whether the generated plot should be
                saved to the './figures' directory or displayed interactively.

    Returns:
        None. Outputs visualizations either to the screen or saves them as files.

    Raises:
        ValueError: If the 'messages' content (Test Input) cannot be found or parsed 
                    as a valid JSON structure.
        Exception: Catches and prints any errors encountered during plotting 
                or file saving (e.g., if array shapes are inconsistent).
    """
    for datum in data:
        test_input_str = datum.get('messages')[0].content if datum.get('messages') else None
        ground_truth = datum.get('ground_truth')
        answer = datum.get('answer')

        if test_input_str:
            test_dict = json.loads(test_input_str.replace("'", '"'))
            test_input = np.array(test_dict.get('test')[0]['input'])
        else:
            raise ValueError('str cannot parsed')

        ground_truth = np.array(ground_truth).squeeze()
        answer = np.array(answer).squeeze()

        _, axes = plt.subplots(1, 3, figsize=(10, 4))
        titles = ['Test Input', 'Ground Truth', 'Answer']
        images = [test_input, ground_truth, answer]

        try:
            for ax, img, title in zip(axes, images, titles):
                ax.imshow(img, cmap=ARC_CMAP, norm=norm)
                ax.set_title(title)
                ax.axis('off')

            plt.tight_layout()

            if is_save:
                if not os.path.isdir('./figures'):
                    os.makedirs('./figures', exist_ok=True)

                plt.savefig(f'./figures/{datum.get("task_id")}.png')
            else:
                plt.show()

            plt.clf()

        except Exception as error:
            print(error)
