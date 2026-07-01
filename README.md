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
├── HELP.md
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
- `HELP.md` contains the detailed user guide in Ukrainian.

## Documentation

- [HELP.md](HELP.md)

