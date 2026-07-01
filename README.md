# ML Trainer

Desktop Python + HTML project for dataset browsing, training, and analysis.

## What This Project Does

- Loads a dataset from a selected folder.
- Trains a model from the `my_project` workflow.
- Shows analysis results and reports in the browser UI.
- Saves settings for repeated runs.

## Main Parts

- `TenserflowML.py` - main Python entry point.
- `Instal.py` - installation or setup helper.
- `metric_learning.py` - training and metric logic.
- `Predict.py` - inference or prediction path.
- `my_project/` - web UI assets and trainer frontend.

## Project Layout

```text
ML-PY/
├── my_project/
├── TenserflowML.py
├── metric_learning.py
├── Predict.py
├── Instal.py
└── README.md
```

## Quick Start

1. Open the project in your Python environment.
2. Run the main launcher.
3. Select the dataset folder.
4. Save settings.
5. Start training.
6. Review results in the UI.

## Notes

- Large build outputs are excluded with `.gitignore`.
- Do not commit `build/`, `dist/`, `*.exe`, `*.zip`, `*.rar`, or log files.

## Detailed Guide

The detailed Ukrainian guide now lives here in the main README.

### How the Program Works

The project has two main parts:

- `HTML` handles the interface, buttons, tabs, tables, folder tree, image mosaic, and charts.
- `Python` handles dataset reading, training, analysis, logging, settings storage, and browser output.

### How To Work

1. Select the dataset folder.
2. Click `Save` to store the path and settings.
3. In the `Training` tab, set training parameters.
4. Click `Training`.
5. In the `Analysis` tab, review categories in `SAMPLES`, run analysis, and inspect results.
6. In the `Charts` tab, review training history and reports.

### External Access

The program is local by default. To open it from another PC over the internet, use one of these options:

- router port forwarding;
- VPN between networks;
- a tunnel instead of direct access.

Important:

- the server listens on port `8000`;
- locally it is available at `http://127.0.0.1:8000/`;
- external access uses port `400` on the router;
- if you connect from another PC, use the external address or tunnel.

### Model Folder Structure

Typical structure:

```text
my_model/
├── SAMPLES/
│   ├── CategoryA/
│   ├── CategoryB/
│   └── CategoryC/
├── model.keras
├── settings.json
└── metric_learning_analysis/ or feature_analysis/
```

`SAMPLES` is the main folder with class categories:

- each subfolder is one category;
- the folder name becomes the class name;
- images inside a category are used as examples for that class.
