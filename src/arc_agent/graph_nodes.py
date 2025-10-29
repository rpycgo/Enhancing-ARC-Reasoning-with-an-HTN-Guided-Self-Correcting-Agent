import json
import re
from typing import Dict, Any
import numpy as np
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import END

from src.prompts.htn_prompt import PROMPT
from .agent_state import AgentState


def analyze_pattern(state: AgentState, llm) -> Dict[str, Any]:
    """
    Analyzes the ARC task data and attempts to deduce the transformation rule, 
    using HTN-style decomposition.
    """
    task_data = state.get('messages')[0].content
    attempts = state.get('attempts', 0) + 1
    feedback = state.get('feedback', '')

    system_prompt = PROMPT
    if attempts == 1:
        prompt = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f'Task Data: {task_data}')
        ]
    else:
        prompt = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=[
                {
                    'type': 'text',
                    'text': f'\n--- PREVIOUS FAILURE FEEDBACK ---\n{feedback}\n--- Task Data: ---\n{task_data}'
                }
            ])
        ]

    response = llm.invoke(prompt)
    raw_content = response.content.strip()

    pattern_summary = 'Parsing Error: Summary Not Found'
    pattern_decomposition = []
    answer = None

    try:
        if raw_content.startswith('```json'):
            raw_content = raw_content.strip('```json').strip('```').strip()

        cleaned_content = raw_content.replace('\n', '').replace('\t', '')
        cleaned_content = re.sub(r'\s*([\[\]\{\}:,])\s*', r'\1', cleaned_content)

        result_json = json.loads(cleaned_content)

        pattern_summary = result_json.get('pattern_summary', pattern_summary)
        answer = result_json.get('answer', answer)
        pattern_decomposition = result_json.get('pattern_decomposition', pattern_decomposition)

    except json.JSONDecodeError as error:
        print(f'JSON Parsing Error: {error}')
        pattern_summary = f'JSON Parsing Error: {error}. Raw response start: {raw_content[:200]}'

    return {
        'pattern_summary': pattern_summary,
        'pattern_decomposition': pattern_decomposition,
        'answer': answer,
        'attempts': attempts,
    }


def validate_pattern(state: AgentState) -> Dict[str, Any]:
    """
    Validates the model's 'answer' against the 'ground_truth' and generates feedback.
    """
    answer = state.get('answer')
    ground_truth = np.array(state.get('ground_truth')).squeeze()

    if ground_truth is None or answer is None:
        return {
            'is_correct': False,
            'feedback': 'CRITICAL ERROR: Ground truth or Answer is missing.'
        }

    is_correct = False
    feedback_text = 'Mismatch, adjusting pattern.'

    try:
        answer_data = answer
        if isinstance(answer, str):
            try:
                answer_data = json.loads(answer)
            except json.JSONDecodeError:
                raise ValueError('Model\'s "answer" field is not a valid JSON array string.')

        answer_array = np.array(answer_data).squeeze()

        if ground_truth.shape != answer_array.shape:
            feedback_text = (
                f'ERROR: Shape Mismatch! Your output shape {answer_array.shape} '
                f'does not match the expected shape {ground_truth.shape}. '
                'The core rule must govern both size and content.'
            )
            is_correct = False
        else:
            is_correct = np.array_equal(ground_truth, answer_array)

            if is_correct:
                feedback_text = 'Validation Successful! The pattern produced the correct output.'
            else:
                mismatch = np.equal(ground_truth, answer_array)
                mismatch_indices = np.argwhere(mismatch == False)
                num_mismatches = len(mismatch_indices)

                sample_mismatches = []
                for idx in mismatch_indices[:5]:
                    row, col = idx[0], idx[1]
                    gt_val = ground_truth[row, col]
                    ans_val = answer_array[row, col]
                    sample_mismatches.append(f'({row},{col}): GT={gt_val}, Your={ans_val}')

                feedback_text = f'''
                ERROR: The output is incorrect ({num_mismatches} cells mismatch).
                The pattern requires revision.
                
                Analyze the following mismatch examples and correct your rule:
                {'; '.join(sample_mismatches)}
                
                Review your Pattern Decomposition (Subtask steps) to find the logical error.
                '''

    except Exception as error:
        feedback_text = (
            f'CRITICAL ERROR: Array conversion failed. Could not compare result. '
            f'Ensure your "answer" field is a valid JSON array string. Error: {error}'
        )
        is_correct = False

    return {
        'is_correct': is_correct,
        'feedback': feedback_text
    }


def key_generation(state: AgentState, llm) -> Dict[str, str]:
    """Generates RAG keywords based on the successful pattern summary."""
    pattern_summary = state.get("pattern_summary", "No pattern summary found.")

    prompt = f'''
    The core transformation rule deduced for the task is: "{pattern_summary}"
    
    Generate 3 to 5 highly specific keywords, separated by commas, suitable for 
    searching a database (RAG) for similar problems or concepts.
    (Example: object separation, central symmetry, red color fill)
    '''

    response = llm.invoke(prompt)
    generated_key = response.content.strip()

    return {'rag_key': generated_key}


def route_on_validation(state: AgentState, max_attempts: int) -> str:
    """Routing function based on validation result and attempt count."""
    is_correct = state.get('is_correct')
    attempts = state.get('attempts', 0)

    if is_correct:
        return 'key_generation'
    elif attempts >= max_attempts:
        return END
    else:
        return 'analyze_pattern'
