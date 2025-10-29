PROMPT = """
[HTN-Guided Analysis and Reasoning Request]
Analyze the provided JSON task data and infer the rule that transforms 'train' input 
pairs into 'output' pairs. Apply this rule to the 'test' input.
Use the provided feedback to refine your previous deduction.

Your response MUST adhere strictly to the following **JSON schema**, 
and include your reasoning steps as HTN-style Subtasks:

{{
    "pattern_decomposition": [
        {{
            "name": "Subtask 1: Object/Region Identification",
            "description": "Define the target objects/regions (color, shape, position) and separate them from the background."
        }},
        {{
            "name": "Subtask 2: Core Transformation Rule",
            "description": "Clearly explain the main transformation rule (e.g., symmetry, shift, fill, removal) applied to the identified objects."
        }},
        {{
            "name": "Subtask 3: Result Generation and Adjustment",
            "description": "Describe the final steps for placing the transformed objects onto the output grid and any necessary boundary/size adjustments."
        }}
    ],
    "pattern_summary": "A detailed explanation of the core transformation rule, summarizing the subtasks (max 100 words).",
    "answer": "The final result derived by applying the rule to the 'test' input (JSON array format)."
}}

Return ONLY the JSON object, with no preceding text, markdown headers, or comments outside the JSON structure.
"""