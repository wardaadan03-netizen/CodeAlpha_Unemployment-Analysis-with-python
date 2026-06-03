import os
import sys
from typing import Optional

# Add project root
sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
# pyrefly: ignore [missing-import]
from src.data_loader import (
    load_and_clean_data,
    get_data_summary,
    check_missing_values
)

# pyrefly: ignore [missing-import]
from src.analysis import (
    analyze_covid_impact,
    analyze_state_performance,
    analyze_seasonal_patterns,
    analyze_labour_participation
)

# pyrefly: ignore [missing-import]
from src.visualization import (
    plot_national_trend,
    plot_rural_urban_comparison,
    plot_state_comparison,
    plot_covid_spike_heatmap,
    plot_seasonal_pattern,
    plot_labour_participation_scatter
)

# pyrefly: ignore [missing-import]
from src.time_series_forecasting import generate_forecast_report
# pyrefly: ignore [missing-import]
from src.shap_explainer import SHAPExplainer
# pyrefly: ignore [missing-import]
from src.clustering import StateClusterAnalyzer
# pyrefly: ignore [missing-import]
from src.risk_analyzer import RiskAnalyzer
# pyrefly: ignore [missing-import]
from src.policy_engine import PolicyRecommendationEngine


def main() -> None:

    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("=" * 70)
    print("AI-POWERED EMPLOYMENT INTELLIGENCE SYSTEM")
    print("=" * 70)

    try:
        print("\n[STEP 1] Loading Dataset...")

        data_path = os.path.join("data", "Unemployment in India.csv")
        df = load_and_clean_data(data_path)

        print(f"Records: {len(df)}")

        print("\n[STEP 2] Data Summary")
        summary = get_data_summary(df)

        print("\n[STEP 3] Missing Values Analysis")
        missing_report = check_missing_values(df)
        print(missing_report if len(missing_report) > 0 else "No Missing Values Found")

        print("\n[STEP 4] COVID Impact Analysis")
        covid_results = analyze_covid_impact(df)

        print(f"Pre-COVID Mean: {covid_results['pre_covid_mean']}%")
        print(f"Post-COVID Mean: {covid_results['post_covid_mean']}%")
        print(f"Change: {covid_results['percentage_change']}%")
        print(f"P-Value: {covid_results['p_value']:.6f}")

        print("\n[STEP 5] State Performance Analysis")
        state_avg, state_covid = analyze_state_performance(df)

        print("\nTop 5 States:")
        for i, (state, row) in enumerate(state_avg.head(5).iterrows(), start=1):
            print(f"{i}. {state} ({row['mean']:.2f}%)")

        print("\n[STEP 6] Seasonal Analysis")
        monthly_pattern = analyze_seasonal_patterns(df)

        if len(monthly_pattern) > 0:
            print(f"Peak: {monthly_pattern['mean'].idxmax()}")

        print("\n[STEP 7] Labour Analysis")
        _, correlation = analyze_labour_participation(df)
        print(f"Correlation: {correlation}")

        print("\n[STEP 8] Visualizations")
        plot_national_trend(df, save_path="outputs/figures")
        plot_rural_urban_comparison(df, save_path="outputs/figures")
        plot_state_comparison(state_avg, save_path="outputs/figures")
        plot_covid_spike_heatmap(df, save_path="outputs/figures")
        plot_seasonal_pattern(monthly_pattern, save_path="outputs/figures")
        plot_labour_participation_scatter(df, save_path="outputs/figures")

        print("\n[STEP 9] Forecasting")
        try:
            generate_forecast_report(df)
        except Exception as e:
            print(f"Forecasting Skipped: {e}")

        print("\n[STEP 10] SHAP Analysis")
        shap_explainer = SHAPExplainer()

        try:
            X, y, shap_values = shap_explainer.train_explainable_model(df)
            shap_explainer.plot_global_importance(X, shap_values, save_path="outputs/figures")
            insights = shap_explainer.get_insights(df)
            print("Top Driver:", insights["top_drivers"][0]["feature"])
        except Exception as e:
            print(f"SHAP Skipped: {e}")

        print("\n[STEP 11] Clustering")
        cluster_model = StateClusterAnalyzer(n_clusters=4)

        clustered_states = cluster_model.fit_clusters(df)

        try:
            cluster_model.visualize_clusters(clustered_states, save_path="outputs/figures")
            clustered_states.to_csv("outputs/reports/state_clusters.csv")
            print(f"Clusters: {clustered_states['Cluster_Name'].nunique()}")
        except Exception:
            pass

        print("\n[STEP 12] Risk Analysis")
        risk_model = RiskAnalyzer()
        risk_data = risk_model.calculate_risk_score(df)
        risk_data.to_csv("outputs/reports/risk_scores.csv")

        print(f"States Analysed: {len(risk_data)}")

        print("\n[STEP 13] Policy Engine")

        policy_engine = PolicyRecommendationEngine(df, risk_data, clustered_states)
        print(policy_engine.generate_executive_summary())

        print("\n[STEP 14] Saving Report")

        with open("outputs/reports/analysis_report.txt", "w", encoding="utf-8") as f:

            f.write("EMPLOYMENT INTELLIGENCE REPORT\n\n")

            for key, value in summary.items():
                f.write(f"{key}: {value}\n")

            f.write("\nCOVID ANALYSIS\n")
            f.write(f"Pre: {covid_results['pre_covid_mean']}\n")
            f.write(f"Post: {covid_results['post_covid_mean']}\n")
            f.write(f"Change: {covid_results['percentage_change']}\n")

        print("\nANALYSIS COMPLETE")

    except Exception as e:
        print("FATAL ERROR:", str(e))


if __name__ == "__main__":
    main()