import os
import pickle
from typing import List, Any
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from src.arc_agent.main_graph import create_arc_workflow
from src.utils.config_loader import load_config
from src.utils.data_loader import load_arc_data


def main(
    model_name: str,
    temperature: float,
    folder_names: List[str],
    targets: List[str],
    **kwargs: Any,
    ) -> None:
    """
    Main execution function to run the ARC problem-solving workflow on a batch of challenges.

    This function loads the challenge data, initializes the Language Model (LLM), 
    sets up the LangGraph workflow with concurrency and attempt limits, executes 
    the batch prediction, calculates key accuracy metrics (overall and per attempt), 
    and serializes the full results to a pickle file.

    Args:
        model_name: The name of the LLM to use (e.g., 'gemini-2.5-flash').
        temperature: The sampling temperature for the LLM.
        folder_names: List of subfolder names (e.g., ['training']) within './data' to load challenges from.
        targets: List of challenge types to include (e.g., ['train', 'evaluation']).
        **kwargs: Arbitrary keyword arguments containing configuration parameters:
                - max_attempts (int): Maximum number of retries allowed per challenge.
                - max_concurrency (int): Maximum number of simultaneous LangGraph executions.
                - max_output (int): Maximum number of challenges to process.
                - results_filename (str): Base name for the output pickle file where results are saved.

    Returns:
        None. Outputs metrics to the console and saves the full results to a file.
    """
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
    )
    max_attempts = kwargs.get('max_attempts', 2)
    max_concurrency = kwargs.get('max_concurrency', 2)
    max_output = kwargs.get('max_output', 10)
    results_filename = kwargs.get('results_filename', 'results_filename')

    challenges = {}
    solutions = {}
    for folder_name in folder_names:
        data = load_arc_data(folder_name)

    for target in targets:
        if (challenge := data.get(f'{target}_challenges')):
            challenges.update(challenge)
        if (solution := data.get(f'{target}_solutions')):
            solutions.update(solution)

    graph = create_arc_workflow(
        llm=llm,
        max_attempts=max_attempts,
    )

    challenge_ids = list(challenges.keys())[:max_output]
    batch_inputs = []
    for challenge_id in challenge_ids:
        query_str = str(challenges.get(challenge_id))
        ground_truth_array = solutions.get(challenge_id)

        inputs = {
            "task_id": challenge_id,
            "messages": [HumanMessage(content=query_str)], 
            "ground_truth": ground_truth_array,
            "attempts": 0,
            "feedback": "",
            "is_correct": False,
            "pattern_summary": "",
            "pattern_decomposition": [],
            "rag_key": "",
            "answer": [[]],
        }
        batch_inputs.append(inputs)

    graph_config = {
        "max_concurrency": max_concurrency,
    }

    batch_results = graph.batch(
        batch_inputs,
        config=graph_config,
    )

    print('-'*25, 'result', '-'*25)
    print(f'Overall Accuracy: {np.mean([result.get("is_correct") for result in batch_results])}')
    print(f'Overall Accuracy: {np.mean([result.get("is_correct") for result in batch_results])}')
    for i in range(1, max_attempts+1):
        print(f'''└-- {i}-th Attempt Correct Accuracy: {sum([result.get("is_correct") for result in batch_results if result.get('attempts') == i]) / len(batch_results)}''')

    if not os.path.isdir('./result'):
        os.makedirs('./result', exist_ok=True)

    with open(f'./result/{results_filename}.pickle', 'wb') as file:
        pickle.dump(batch_results, file)


if __name__ == '__main__':
    load_dotenv()
    config = load_config()

    main(**config)
