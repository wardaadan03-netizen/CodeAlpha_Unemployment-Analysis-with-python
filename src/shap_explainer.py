import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import warnings

warnings.filterwarnings("ignore")


class SHAPExplainer:
    """
    SHAP-based Model Explainability
    """

    def __init__(self):
        self.model = None
        self.explainer = None

    def prepare_features(self, df):
        """
        Prepare features for SHAP analysis
        """

        features = df.groupby(["Region", "Date"]).agg({
            "Unemployment_Rate": "first",
            "Labour_Participation_Rate": "first",
            "Month": "first"
        }).reset_index()

        features = features.sort_values(["Region", "Date"])

        features["Prev_Month_Unemp"] = (
            features.groupby("Region")["Unemployment_Rate"]
            .shift(1)
        )

        features["Unemp_Change"] = (
            features["Unemployment_Rate"]
            - features["Prev_Month_Unemp"]
        )

        features.dropna(inplace=True)

        X = features[
            [
                "Labour_Participation_Rate",
                "Month",
                "Prev_Month_Unemp",
                "Unemp_Change"
            ]
        ]

        y = features["Unemployment_Rate"]

        return X, y

    def train_explainable_model(self, df):
        """
        Train Random Forest and generate SHAP values
        """

        X, y = self.prepare_features(df)

        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            random_state=42
        )

        self.model.fit(X, y)

        self.explainer = shap.TreeExplainer(self.model)

        shap_values = self.explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        return X, y, shap_values

    def plot_global_importance(
        self,
        X,
        shap_values,
        save_path=None
    ):
        """
        Global SHAP feature importance
        """

        plt.figure(figsize=(10, 6))

        shap.summary_plot(
            shap_values,
            X,
            plot_type="bar",
            show=False
        )

        plt.title(
            "Global Feature Importance (SHAP)",
            fontsize=14,
            fontweight="bold"
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(
                f"{save_path}/7_shap_importance.png",
                dpi=300,
                bbox_inches="tight"
            )

        plt.show()

    def plot_shap_summary(
        self,
        X,
        shap_values,
        save_path=None
    ):
        """
        Detailed SHAP Summary Plot
        """

        shap.summary_plot(
            shap_values,
            X,
            show=False
        )

        if save_path:
            plt.savefig(
                f"{save_path}/8_shap_summary.png",
                dpi=300,
                bbox_inches="tight"
            )

        plt.show()

    def get_insights(self, df):
        """
        Extract feature importance insights
        """

        X, y, shap_values = self.train_explainable_model(df)

        mean_shap = np.abs(shap_values).mean(axis=0)

        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": mean_shap
        })

        feature_importance = feature_importance.sort_values(
            by="Importance",
            ascending=False
        )

        top_drivers = feature_importance.head(3)

        return {
            "top_drivers": top_drivers.to_dict("records"),
            "key_insight":
                f"{top_drivers.iloc[0]['Feature']} "
                f"is the strongest predictor of unemployment."
        }