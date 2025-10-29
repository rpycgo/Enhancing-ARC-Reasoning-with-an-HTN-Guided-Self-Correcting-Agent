# 🚀 Structured-Abstraction-Enhancing-ARC-Reasoning-with-an-HTN-Guided-LLM-Agent

This repository contains the implementation of a novel hybrid Knowledge-Based AI (KBAI) system designed to solve the Abstraction and Reasoning Corpus (ARC) challenge. Our approach leverages the structural power of Hierarchical Task Networks (HTN) to constrain the abstract reasoning capabilities of Large Language Models (LLMs), moving beyond purely statistical inference.

The core contribution is a Structured Reasoning Agent that integrates the HTN decomposition into the LLM's prompt and features an advanced Iterative Self-Correction Loop designed for future implementation.

---

## 💡 Methodology Highlights

Our system is built on a structured **Single-Pass HTN Inference** and is set up for **Future Work** focused on robust self-correction.

* **HTN-Guided Decomposition:** The Analyst Agent is forced to break down every ARC task into three sequential, verifiable subtasks (**Object Identification, Core Transformation Rule, and Result Generation**).
* **Performance:** The HTN-Guided structure alone boosts accuracy from a **$0.2593$ Baseline** to **$0.5000$** on the test subset, demonstrating the necessity of KBAI constraints.
* **Evaluation:** The system is compiled using **LangGraph** to manage the state and control flow, enabling batch execution and detailed metric tracking.

---

## 📂 Project Structure

This project follows a standard modular Python structure, separating configuration, utilities, and core logic (the ARC Agent).

```
.
├── config/
│   └── config.yaml             # Main configuration for the run (attempts, concurrency, output limits).
├── data/                       # Contains the full ARC dataset sub-categorized by source (e.g., ARC-AGI-1/).
    ├──ARC-AGI-1
    ├──ARC-AGI-2
    └──problems
├── figures/                    # Output directory for saved visualizations.
├── result/                     # Output directory for result files.
│   └── results.pickle          # Saved raw batch execution results.
├── src/
│   ├── arc_agent/              # Core Agent logic and workflow definitions.
│   │   ├── __init__.py
│   │   ├── agent_state.py      # TypedDict defining the state for LangGraph.
│   │   ├── graph_nodes.py      # Implementation of Analyst, Validation, and RAG nodes.
│   │   └── main_graph.py       # Function to create and compile the LangGraph workflow.
│   ├── config/                 # Configuration files (e.g., config.yaml is usually linked/imported here).
│   ├── prompts/                # LLM system prompts
│   │   └── htn_prompt.py       # System prompt
│   └── utils/                  # Helper functions (config loading, data handling).
│       ├── __init__.py
│       ├── config_loader.py    # Function to load YAML configuration.
│       ├── data_loader.py      # Functions to load ARC JSON files and load_pickle_data.
│       └── visualization.py    # Logic to visualize predictions vs. ground truth.
├── .env                        # Stores GOOGLE_API_KEY and other sensitive variables (IGNORED by Git).
├── .gitignore                  # Specifies files/folders to exclude (e.g., /result, /.env, /__pycache__).
├── README.md                   # This file.
├── RUN_BATCH.py                # Main script to execute the ARC workflow batch.
└── visualize_results.py        # Script to load results.pickle and output visualizations.
```

## ⚙️ Setup and Execution

### Prerequisites

1.  **Python:** Python 3.9+ is recommended.
2.  **Dependencies:** Install required libraries (LangChain, LangGraph, numpy, PyYAML, python-dotenv, matplotlib).

    ```bash
    pip install -r requirements.txt 
    ```
    *(Assuming a `requirements.txt` file exists with the necessary libraries.)*

### Configuration

#### 1. API Key Setup

Create a file named **`.env`** in the project root directory and add your Gemini API key:
```
GOOGLE_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

#### 2. Run Settings

Modify the `src/config/config.yaml` file to set global parameters for the evaluation run:

```yaml
# src/config/config.yaml
max_attempts: 2
max_concurrency: 2
max_output: 50
model_name: "gemini-2.5-flash"
temperature: 0.7
folder_names: ["ARC-AGI-1", "ARC-AGI-2"]
targets: ["train"]
results_filename: results
```
- max_attempts: Defines the **maximum number of inference attempts** (retries) the Agent is allowed per ARC challenge. This governs the potential length of the Self-Correction loop.
- max_concurrency: Sets the maximum number of **simultaneous LangGraph executions** allowed during batch processing. This manages API rate limits and controls system load.
- max_output: Limits the **total number of ARC challenges processed** during the evaluation run. Used to manage experiment time and scope.
- model_name: Specifies the **Large Language Model (LLM)** to be used for the core reasoning and pattern analysis.
- temperature: Sets the **creativity or randomness** of the LLM's responses. A value of 0.7 introduces moderate variability in the rule inference process.
- folder_names: Lists the subfolders within the `./data/` directory from which challenge files should be loaded.
- targets: Specifies which set of ARC challenges to target for the run (e.g., using files labeled `*_training_challenges.json`).
- results_filename: The base file name for the serialized output file saved in the `./result/` directory (e.g., resulting in results.pickle).

#### 3. Running the Evaluation
```bash
python run_batch.py
```
The results will be saved to ./result/results.pickle.


#### 4. Visualizing the Results
To load the saved prediction data and generate comparison plots:

1. Display only:
    ```bash
    python visualize_results.py ./result/results.pickle
    ```

2. Save plots to `./figures/`:
    ```bash
    python visualize_results.py ./result/results.pickle --save
    ```