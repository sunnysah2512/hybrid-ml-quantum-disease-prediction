# Hybrid AI + Quantum Clinical Decision Support System

A B.Tech major-project prototype for multi-disease prediction using classical machine learning, a quantum-kernel model, and explainable AI.

## What it does

1. Accepts a labelled healthcare CSV.
2. Automatically handles numeric and categorical features.
3. Trains Logistic Regression, Random Forest and XGBoost.
4. Combines the three with a soft Voting Classifier.
5. Optionally trains a 4-qubit quantum-kernel SVM using PennyLane's `default.qubit` simulator.
6. Shows disease prediction, model confidence and class probabilities.
7. Uses SHAP to explain the XGBoost component for the predicted class.
8. Shows accuracy, precision, recall, F1 and confusion matrices.

## Important

The included demo dataset is **synthetic** and only demonstrates the application flow. It must not be used for clinical care or presented as real medical evidence.

The system is a research/education prototype, not a medical diagnosis device.

## Recommended Python

PennyLane 0.45.1 currently requires **Python 3.11 or newer** and lists support for Python 3.11–3.14. Keep a dedicated virtual environment.

## Install on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

```powershell
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Train directly from a CSV

```powershell
python train_model.py --data data\your_dataset.csv --target disease
```

Skip the quantum model during development if training is slow:

```powershell
python train_model.py --data data\your_dataset.csv --target disease --no-quantum
```

## Dataset format

The application works best when the target column is called `disease`. You can select another target column in the sidebar.

Example:

```text
age,gender,blood_pressure,oxygen_level,fever,cough,chest_pain,shortness_of_breath,disease
58,Male,150,95,No,No,Yes,Yes,Heart Disease
32,Female,118,98,Yes,Yes,No,No,Flu
```

## Project architecture

Patient Data -> Preprocessing -> LR/RF/XGBoost + Quantum Kernel -> Voting Ensemble -> Prediction + Confidence -> SHAP Explanation -> Decision Support

## How to present the quantum contribution

Do not claim the quantum model is automatically better. The research contribution is to compare a small quantum-kernel model against the classical baselines and analyze performance, runtime and agreement/disagreement.
