# Automated Architectural Linter
**King's College London (6CCS3PRJ) Final Year Project**  
**Author:** Ryan Chen Yi Hung

## Overview
This repository contains the complete source code for the Automated Architectural Linter. The framework is designed to automate the decomposition of legacy monolithic software systems by modelling source code as a directed dependency graph and applying the Leiden unsupervised community detection algorithm. It also features a novel Explainable AI (XAI) evaluation suite based on gravitational pull and counterfactual simulations.

## Environment and Setup
The framework is written in Python 3.11.

Install the required mathematical and graph processing dependencies:
```bash
pip install -r requirements.txt
```

## Command-Line Execution
The pipeline is designed to be executed sequentially from the terminal. 

### Stage 0: AST Unrolling
Flattens the nested target directory into a single flat namespace to allow unambiguous graph mapping. 
*(Note: Target the core application logic directory rather than a project's root folder to avoid skewing metrics with external boilerplate).*
```bash
python flatten.py <target_directory> <flattened_output_directory>
```

### Stage 1: Graph Translation
Generates the directed edge list from the flattened AST.
```bash
python mapper.py <flattened_output_directory> --output edges.csv
```

### Stage 2: Community Detection
Calculates degree centrality, suppresses passive hubs, and applies the Leiden algorithm sequentially.
```bash
python architect.py --edges edges.csv --output clusters.json
```

### Stage 3: Architectural Auditing
Applies Johnson's Algorithm (A001) and boundary cohesion measurements (A002) to produce the final integrity report.
```bash
python validator.py --edges edges.csv --clusters clusters.json
```

## Explainable AI Evaluation Suite
The XAI metrics discussed in the Evaluation chapter of the dissertation can be independently verified using the evaluation orchestration script. This script executes threshold sensitivity sweeps, empirical perturbation tests, and counterfactual edge simulations automatically.

```bash
python run_xai_eval.py \
      --edges edges.csv \
      --clusters clusters.json \
      --flat-dir <flattened_output_directory> \
      --output report.txt
```

## Datasets
The experimental phase of the dissertation utilized three open-source real-world codebases. To reproduce the evaluation findings, you must download the target codebases and generate the flattened artifacts. 

The evaluation datasets are:
1. `flask-realworld-example-app` (Test 1)
2. `modular-monolith-fastapi` (Test 2)
3. `flasky` (Test 3)

To prepare them for the pipeline:
```bash
# 1. Clone or download the target repository from GitHub
$ git clone <repository_url> target_directory

# 2. Run the flattening stage to isolate the application logic
$ python flatten.py target_directory/app flattened_output_directory
```
The resulting `flattened_output_directory` is then passed into `mapper.py` to begin the architectural analysis pipeline.
