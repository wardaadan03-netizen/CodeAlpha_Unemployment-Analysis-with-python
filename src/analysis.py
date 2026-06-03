import pandas as pd
import numpy as np
from scipy import stats


def analyze_covid_impact(df):
    """
    Analyze COVID-19 impact on unemployment
    """

    pre_covid = df[df['Date'] < '2020-03-25']['Unemployment_Rate'].dropna()
    post_covid = df[df['Date'] >= '2020-03-25']['Unemployment_Rate'].dropna()

    t_stat, p_value = stats.ttest_ind(
        pre_covid,
        post_covid,
        equal_var=False
    )

    pre_mean = pre_covid.mean()
    post_mean = post_covid.mean()

    pct_change = ((post_mean - pre_mean) / pre_mean) * 100

    results = {
        "pre_covid_mean": round(pre_mean, 2),
        "post_covid_mean": round(post_mean, 2),
        "percentage_change": round(pct_change, 2),
        "t_statistic": round(t_stat, 3),
        "p_value": round(p_value, 6),
        "significant": p_value < 0.05,
        "sample_size_pre": len(pre_covid),
        "sample_size_post": len(post_covid)
    }

    return results


def analyze_state_performance(df):
    """
    Analyze unemployment by state
    """

    state_avg = (
        df.groupby("Region")["Unemployment_Rate"]
        .agg(["mean", "std", "count"])
        .round(2)
        .sort_values("mean", ascending=False)
    )

    state_covid = (
        df.groupby(["Region", "Covid_Period"])["Unemployment_Rate"]
        .mean()
        .unstack()
    )

    if "Pre-COVID" in state_covid.columns and "Post-COVID" in state_covid.columns:

        state_covid["Change"] = (
            state_covid["Post-COVID"] -
            state_covid["Pre-COVID"]
        )

        state_covid["Pct_Change"] = (
            state_covid["Change"] /
            state_covid["Pre-COVID"]
        ) * 100

        state_covid = state_covid.sort_values(
            "Change",
            ascending=False
        )

    return state_avg, state_covid.round(2)


def analyze_seasonal_patterns(df):
    """
    Analyze seasonal patterns using pre-COVID data
    """

    pre_covid = df[df["Covid_Period"] == "Pre-COVID"]

    monthly_pattern = (
        pre_covid.groupby("Month")["Unemployment_Rate"]
        .agg(["mean", "std"])
        .round(2)
    )

    month_names = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sep",
        10: "Oct",
        11: "Nov",
        12: "Dec"
    }

    monthly_pattern.index = [
        month_names.get(month, month)
        for month in monthly_pattern.index
    ]

    return monthly_pattern


def analyze_labour_participation(df):
    """
    Analyze labour participation trends
    """

    lpr_analysis = (
        df.groupby("Covid_Period")["Labour_Participation_Rate"]
        .agg(["mean", "std"])
        .round(2)
    )

    correlation = df["Unemployment_Rate"].corr(
        df["Labour_Participation_Rate"]
    )

    return lpr_analysis, round(correlation, 3)

