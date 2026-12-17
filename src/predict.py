
from pathlib import Path
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
from .preprocessing import FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "dataset" / "weatherAUS.csv"

NUMERIC_RANGES = {
    "MinTemp": (-20, 60),
    "MaxTemp": (-20, 60),
    "Rainfall": (0, 500),
    "Evaporation": (0, 100),
    "Sunshine": (0, 24),
    "WindGustSpeed": (0, 200),
    "WindSpeed9am": (0, 150),
    "WindSpeed3pm": (0, 150),
    "Humidity9am": (0, 100),
    "Humidity3pm": (0, 100),
    "Pressure9am": (850, 1100),
    "Pressure3pm": (850, 1100),
    "Cloud9am": (0, 9),
    "Cloud3pm": (0, 9),
    "Temp9am": (-20, 60),
    "Temp3pm": (-20, 60),
    "Month": (1, 12)
}

DEFAULTS = {
    "MinTemp": 15,
    "MaxTemp": 25,
    "Rainfall": 0,
    "Evaporation": 5,
    "Sunshine": 8,
    "WindGustSpeed": 35,
    "WindSpeed9am": 10,
    "WindSpeed3pm": 15,
    "Humidity9am": 70,
    "Humidity3pm": 50,
    "Pressure9am": 1015,
    "Pressure3pm": 1012,
    "Cloud9am": 4,
    "Cloud3pm": 4,
    "Temp9am": 18,
    "Temp3pm": 24,
    "Month": 6
}


def get_categories(column):
    df = pd.read_csv(DATA_PATH, usecols=[column])
    return sorted(
        df[column].dropna().astype(str).unique().tolist()
    )


def get_numeric_input(feature):
    minimum, maximum = NUMERIC_RANGES[feature]
    default = DEFAULTS[feature]

    while True:
        value = input(
            f"{feature} ({minimum} to {maximum}): "
        ).strip()

        if value == "":
            return float(default)

        try:
            number = float(value)

            if not minimum <= number <= maximum:
                print(
                    f"Please enter a value between "
                    f"{minimum} and {maximum}."
                )
                continue

            return number

        except ValueError:
            print("Invalid input. Please enter a number.")


def get_choice(feature, default):
    if feature == "RainToday":
        choices = ["No", "Yes"]
    else:
        choices = get_categories(feature)

    print(f"\n{feature}:")

    for index, choice in enumerate(choices, start=1):
        print(f"{index}. {choice}")

    while True:
        value = input("Choose a number: ").strip()

        if value == "":
            return default

        try:
            index = int(value)

            if 1 <= index <= len(choices):
                return choices[index - 1]

            print("Invalid selection. Try again.")

        except ValueError:
            print("Please enter a valid number.")


def validate_temperatures(values):
    while values["MinTemp"] > values["MaxTemp"]:
        print("MinTemp cannot be greater than MaxTemp.")
        values["MinTemp"] = get_numeric_input("MinTemp")

    while not (
        values["MinTemp"] <= values["Temp9am"]
        <= values["MaxTemp"]
    ):
        print("Temp9am must be between MinTemp and MaxTemp.")
        values["Temp9am"] = get_numeric_input("Temp9am")

    while not (
        values["MinTemp"] <= values["Temp3pm"]
        <= values["MaxTemp"]
    ):
        print("Temp3pm must be between MinTemp and MaxTemp.")
        values["Temp3pm"] = get_numeric_input("Temp3pm")


def main():
    model_paths = {
        "ANN": MODEL_DIR / "ann.keras",
        "DNN": MODEL_DIR / "dnn.keras"
    }

    preprocessor_path = MODEL_DIR / "preprocessor.joblib"

    for path in list(model_paths.values()) + [preprocessor_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Train the models first."
            )

    print("\nWEATHER PREDICTION SYSTEM")
    print("\nEnter today's weather information.")
    print("Press Enter to use the default value.")

    values = {}

    for feature in DEFAULTS:
        values[feature] = get_numeric_input(feature)

    validate_temperatures(values)

    print("\nSelect weather details.")

    values["Location"] = get_choice("Location", "Albury")
    values["WindGustDir"] = get_choice("WindGustDir", "N")
    values["WindDir9am"] = get_choice("WindDir9am", "N")
    values["WindDir3pm"] = get_choice("WindDir3pm", "N")
    values["RainToday"] = get_choice("RainToday", "No")

    input_data = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    preprocessor = joblib.load(preprocessor_path)

    transformed_data = preprocessor.transform(
        input_data
    ).astype("float32")

    results = {}

    for name, path in model_paths.items():
        model = load_model(path)

        probability = float(
            model.predict(
                transformed_data,
                verbose=0
            )[0][0]
        )

        prediction = (
            "Yes - Rain expected"
            if probability >= 0.5
            else "No - Rain not expected"
        )

        results[name] = prediction

        print(f"\n{name} Prediction")
        print(f"Result: {prediction}")
        print(f"Rain score: {probability:.2%}")

    print("\nPrediction completed successfully.")


if __name__ == "__main__":
    main()
