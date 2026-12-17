
# Weather Prediction Using ANN and DNN

## Project Overview

This project uses Artificial Neural Networks (ANN) and Deep Neural Networks (DNN) to predict whether it will rain tomorrow using historical Australian weather data.

The project applies machine learning preprocessing, neural network training, hyperparameter tuning, and model evaluation.

## Objectives

- Predict RainTomorrow (Rain or No Rain).
- Build and compare ANN and DNN models.
- Tune neural network hyperparameters.
- Evaluate models using classification metrics.
- Make predictions using trained models.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure

```text
Weather_ANN_DNN_Project/
│
├── dataset/
│   └── weatherAUS.csv
│
├── models/
│   ├── ann.keras
│   ├── dnn.keras
│   └── preprocessor.joblib
│
├── results/
│   ├── ann_confusion_matrix.png
│   ├── dnn_confusion_matrix.png
│   ├── ann_training.png
│   ├── dnn_training.png
│   ├── roc_curve_comparison.png
│   ├── comparison.json
│   ├── hyperparameter_tuning.csv
│   └── best_hyperparameters.json
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── ann_model.py
│   ├── dnn_model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses the WeatherAUS dataset (`weatherAUS.csv`).

Place the dataset inside the `dataset` folder:

```text
dataset/weatherAUS.csv
```

The dataset is not included in this GitHub repository. Obtain the dataset separately before running the project.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bidhatadev/Weather_ANN_DNN_Project.git
```

### 2. Open the project directory

```bash
cd Weather_ANN_DNN_Project
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

Run the main application:

```bash
python main.py
```

The application provides three options:

1. Train ANN and DNN models.
2. Evaluate both models.
3. Predict using trained models.

## Hyperparameter Tuning

The project experiments with different configurations of:

- Number of neurons
- Number of hidden layers
- Dropout rate
- Learning rate
- Batch size
- Optimizer (Adam and RMSprop)

Six ANN and six DNN configurations are tested.

The best configurations are selected using validation AUC.

Run training directly:

```bash
python -m src.train
```

The tuning process generates:

- `hyperparameter_tuning.csv`
- `best_hyperparameters.json`
- ANN and DNN training graphs
- Trained ANN and DNN models

## Model Evaluation

Run:

```bash
python -m src.evaluate
```

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

## Prediction

Run:

```bash
python -m src.predict
```

Alternatively, select the prediction option from `main.py`.

## Models

### Artificial Neural Network (ANN)

A neural network with a configurable hidden-layer architecture for binary classification.

### Deep Neural Network (DNN)

A deeper neural network with multiple hidden layers for binary classification.

## Author

**Bidhata Dev**

GitHub: https://github.com/Bidhatadev

## License

This project is intended for educational and academic purposes.
