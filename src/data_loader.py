import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")


# =========================
# LOAD + CLEAN DATA
# =========================
def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load and clean unemployment dataset safely
    """

    # Load dataset
    df = pd.read_csv(filepath)

    print("\n====================")
    print("DATA LOADING CHECK")
    print("====================")
    print("Original Shape:", df.shape)

    # Clean column names
    df.columns = df.columns.str.strip()

    print("\nColumns Found:")
    print(df.columns.tolist())

    # Remove fully empty rows
    df = df.dropna(how="all")

    # Check required column
    if "Date" not in df.columns:
        raise ValueError(
            f"'Date' column missing. Available columns: {df.columns.tolist()}"
        )

    # =========================
    # DATE CONVERSION (FIXED)
    # =========================
    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    print("\nInvalid Date Rows:", df["Date"].isna().sum())

    # Drop invalid dates
    df = df.dropna(subset=["Date"])

    print("Shape after Date cleaning:", df.shape)

    # =========================
    # RENAME COLUMNS
    # =========================
    rename_map = {
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate"
    }

    df = df.rename(columns=rename_map)

    # =========================
    # NUMERIC CONVERSION
    # =========================
    numeric_cols = [
        "Unemployment_Rate",
        "Employed",
        "Labour_Participation_Rate"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove missing target values
    if "Unemployment_Rate" in df.columns:
        df = df.dropna(subset=["Unemployment_Rate"])

    print("Shape after cleaning:", df.shape)

    # =========================
    # FEATURE ENGINEERING
    # =========================
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Month_Name"] = df["Date"].dt.strftime("%B")
    df["YearMonth"] = df["Date"].dt.to_period("M")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

    # pyrefly: ignore [name-defined]
    df["Covid_Period"] = np.where(
        df["Date"].lt(pd.Timestamp("2020-03-25")),
        "Pre-COVID",
        "Post-COVID"
    )

    print("\nFinal Dataset Shape:", df.shape)

    return df


# =========================
# DATA SUMMARY
# =========================
def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Safe dataset summary
    """

    summary = {
        "Total Records": len(df),
        "States": df["Region"].nunique() if "Region" in df.columns else 0,
        "Areas": df["Area"].unique().tolist() if "Area" in df.columns else [],
        "Mean Unemployment Rate": round(df["Unemployment_Rate"].mean(), 2)
        if "Unemployment_Rate" in df.columns else 0,
        "Median Unemployment Rate": round(df["Unemployment_Rate"].median(), 2)
        if "Unemployment_Rate" in df.columns else 0,
        "Max Unemployment Rate": round(df["Unemployment_Rate"].max(), 2)
        if "Unemployment_Rate" in df.columns else 0,
        "Min Unemployment Rate": round(df["Unemployment_Rate"].min(), 2)
        if "Unemployment_Rate" in df.columns else 0,
    }

    return summary


# =========================
# MISSING VALUES REPORT
# =========================
def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Missing values report
    """

    missing = df.isnull().sum()

    report = pd.DataFrame({
        "Missing Values": missing,
        "Percentage": (missing / len(df)) * 100
    })

    return report[report["Missing Values"] > 0]


# =========================
# TEST RUN (OPTIONAL)
# =========================
if __name__ == "__main__":

    file_path = r"C:\Users\HP\Documents\Unemployment Analysis with Python\data\Unemployment in India.csv"

    df = load_and_clean_data(file_path)

    print("\nFIRST 5 ROWS")
    print(df.head())

    print("\nSUMMARY")
    print(get_data_summary(df))

    print("\nMISSING VALUES")
    print(check_missing_values(df))