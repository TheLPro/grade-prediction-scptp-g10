from typing import Tuple, List
import io

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import streamlit as st

REQUIRED_COLUMNS = {
    "Course_Name",
    "Grade",
    "Grade_Level",
    "EarnedCrHrs",
    "StoreCode",
    "TermID",
    "Identifier",
}


def validate_dataframe(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {', '.join(sorted(missing))}."
        )
    if df.empty:
        raise ValueError("Uploaded CSV is empty.")
    if df["Identifier"].isnull().all():
        raise ValueError("Identifier column contains no values.")


def normalize_grade_value(value) -> float:
    if pd.isna(value):
        return np.nan
    try:
        return float(value)
    except Exception:
        text = str(value).strip().lower()
        if text in {"pass", "p"}:
            return 4.0
        if text in {"fail", "f"}:
            return 0.0
        return np.nan


def prepare_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Grade_numeric"] = df["Grade"].apply(normalize_grade_value)
    # prefer numeric TermID sorting; if non-numeric leave as string sort
    if pd.api.types.is_numeric_dtype(df["TermID"]):
        df = df.sort_values(["Identifier", "Course_Name", "TermID", "StoreCode"])
    else:
        df = df.sort_values(["Identifier", "Course_Name", "StoreCode", "TermID"])
    return df


def build_sliding_windows(
    df: pd.DataFrame, course_name: str, window_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    rows_x: List[List[float]] = []
    rows_y: List[float] = []

    grouped = df[df["Course_Name"] == course_name].groupby("Identifier")
    for _id, group in grouped:
        grades = group["Grade_numeric"].dropna().values
        if len(grades) <= window_size:
            # not enough data from this student to form a sample
            continue
        for i in range(len(grades) - window_size):
            x = grades[i : i + window_size]
            y = grades[i + window_size]
            if np.isnan(x).any() or np.isnan(y):
                continue
            rows_x.append(list(x))
            rows_y.append(float(y))

    if not rows_x:
        return np.empty((0, window_size)), np.empty((0,))
    return np.array(rows_x), np.array(rows_y)

def train_svr_model(x: np.ndarray, y: np.ndarray) -> Pipeline:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
        ]
    )
    pipeline.fit(x, y)
    return pipeline


def recursive_predict(
    model: Pipeline, recent_history: List[float], n_steps: int
) -> List[float]:
    
    preds: List[float] = []
    window = list(recent_history)
    window_size = len(window)
    for _ in range(n_steps):
        x = np.array(window[-window_size:]).reshape(1, -1)
        pred = float(model.predict(x)[0])
        preds.append(pred)
        window.append(pred)
    return preds


def plot_history_and_predictions(
    history: List[float], predictions: List[float], student_id: str, course_name: str
) -> plt.Figure:
    """Produce a matplotlib figure showing history and prediction line."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x_hist = list(range(1, len(history) + 1))
    x_pred = list(range(len(history) + 1, len(history) + 1 + len(predictions)))

    ax.plot(x_hist, history, marker="o", label="Historic grades")
    ax.plot(x_pred, predictions, marker="o", linestyle="dashed", label="Predictions")
    ax.set_title(f"Grades for {student_id} in {course_name}")
    ax.set_xlabel("Sequential assessment index")
    ax.set_ylabel("Grade (numeric)")
    ax.set_ylim(0, 8)  # grade scale typically 1-7
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig

def main():
    st.set_page_config(page_title="Grade Predictor (SVR)", layout="centered")
    st.title("Grade predictor — Support Vector Regression")
    st.write(
        "Upload a CSV with columns: Course_Name, Grade, Grade_Level, EarnedCrHrs, StoreCode, TermID, Identifier."
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    sample_button = st.button("Show example CSV format")

    if sample_button:
        sample_df = pd.DataFrame(
            [
                {
                    "Identifier": "S1",
                    "Course_Name": "Math 9 - Standard",
                    "Grade": 5,
                    "Grade_Level": 9,
                    "EarnedCrHrs": 1,
                    "StoreCode": "SC1",
                    "TermID": 202401,
                },
                {
                    "Identifier": "S1",
                    "Course_Name": "Math 9 - Standard",
                    "Grade": 6,
                    "Grade_Level": 9,
                    "EarnedCrHrs": 1,
                    "StoreCode": "SC2",
                    "TermID": 202402,
                },
                {
                    "Identifier": "S2",
                    "Course_Name": "Math 9 - Standard",
                    "Grade": 4,
                    "Grade_Level": 9,
                    "EarnedCrHrs": 1,
                    "StoreCode": "SC1",
                    "TermID": 202401,
                },
            ]
        )
        st.dataframe(sample_df)

    if uploaded is None:
        st.info("Upload a CSV to continue or press the example button.")
        return

    try:
        # read CSV
        content = uploaded.getvalue()
        df = pd.read_csv(io.BytesIO(content))
        validate_dataframe(df)
    except Exception as exc:
        st.error(f"Error reading CSV: {exc}")
        return

    # preprocessing
    df = prepare_and_sort(df)
    st.success("CSV loaded and validated.")

    # course selection
    course_options = sorted(df["Course_Name"].dropna().unique().tolist())
    if not course_options:
        st.error("No Course_Name values found after cleaning.")
        return
    course_name = st.selectbox("Select Course / class to predict", course_options)

    student_options = sorted(df["Identifier"].dropna().unique().tolist())
    student_id = st.selectbox("Select student Identifier", student_options)

    window_size = st.slider("Window size (number of past grades used as features)", 1, 6, 3)
    n_predictions = st.slider("Number of future grades to predict", 1, 20, 1)
    train_button = st.button("Train model and predict")

    if not train_button:
        st.info("Select parameters and press Train model and predict.")
        return

    # Build training set
    x_train, y_train = build_sliding_windows(df, course_name, window_size)
    if x_train.size == 0:
        st.error(
            "Not enough data to train a model for that course. "
            "Try a smaller window size or add more historical rows for that course."
        )
        return

    # Train model
    try:
        model = train_svr_model(x_train, y_train)
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        return

    # Evaluate with cross validation
    try:
        scores = cross_val_score(model, x_train, y_train, scoring="neg_mean_absolute_error", cv=3)
        mean_mae = float(-scores.mean())
        st.write(f"Cross validated MAE (approx): {mean_mae:.3f}")
    except Exception:
        st.write("Cross validation skipped due to small sample size or other issues.")

    # Get history for selected student and course
    student_course = df[(df["Identifier"] == student_id) & (df["Course_Name"] == course_name)]
    history_values = student_course["Grade_numeric"].dropna().tolist()
    if len(history_values) == 0:
        st.error("Selected student has no numeric grades for this course.")
        return

    # If student has fewer than window_size values, use last available and pad with population mean
    recent = history_values[-window_size:]
    if len(recent) < window_size:
        pad_needed = window_size - len(recent)
        global_mean = float(np.nanmean(df[df["Course_Name"] == course_name]["Grade_numeric"]))
        if np.isnan(global_mean):
            global_mean = float(np.nanmean(df["Grade_numeric"].dropna()))
        recent = [global_mean] * pad_needed + recent
        st.write(
            f"Not enough recent grades for the selected student. "
            f"Padded the input with population mean ({global_mean:.2f})."
        )

    # Predict
    try:
        preds = recursive_predict(model, recent, n_predictions)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    # Round predictions sensibly
    preds_rounded = [round(float(p), 2) for p in preds]
    st.write(f"Predicted next {n_predictions} grades (numeric): {preds_rounded}")

    # Plot
    fig = plot_history_and_predictions(history_values, preds_rounded, student_id, course_name)
    st.pyplot(fig)

    # Offer download of results
    results_df = pd.DataFrame(
        {
            "type": ["historic"] * len(history_values) + ["predicted"] * len(preds_rounded),
            "position": list(range(1, len(history_values) + 1))
            + list(range(len(history_values) + 1, len(history_values) + 1 + len(preds_rounded))),
            "grade": history_values + preds_rounded,
        }
    )
    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")


if __name__ == "__main__":
    main()
