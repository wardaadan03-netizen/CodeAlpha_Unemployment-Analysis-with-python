import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Modern dark theme
plt.style.use("dark_background")
sns.set_theme(style="darkgrid")

# ==========================================
# NATIONAL TREND
# ==========================================

def plot_national_trend(df, save_path=None):

    national_trend = (
        df.groupby('YearMonth')['Unemployment_Rate']
        .mean()
        .reset_index()
    )

    national_trend['YearMonth_str'] = national_trend['YearMonth'].astype(str)

    fig, ax = plt.subplots(figsize=(14, 7))

    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    ax.plot(
        national_trend['YearMonth_str'],
        national_trend['Unemployment_Rate'],
        color='#00FFFF',
        linewidth=3,
        marker='o',
        markersize=8
    )

    ax.fill_between(
        range(len(national_trend)),
        national_trend['Unemployment_Rate'],
        color='#00FFFF',
        alpha=0.25
    )

    ax.set_title(
        "National Unemployment Trend",
        fontsize=18,
        fontweight='bold'
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Unemployment Rate (%)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/1_national_trend.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()


# ==========================================
# RURAL VS URBAN
# ==========================================

def plot_rural_urban_comparison(df, save_path=None):

    rural_urban = (
        df.groupby(['YearMonth', 'Area'])['Unemployment_Rate']
        .mean()
        .reset_index()
    )

    rural_urban['YearMonth_str'] = rural_urban['YearMonth'].astype(str)

    fig, ax = plt.subplots(figsize=(14, 7))

    colors = {
        "Rural": "#00E5FF",
        "Urban": "#FF4081"
    }

    for area in rural_urban['Area'].unique():

        data = rural_urban[rural_urban['Area'] == area]

        ax.plot(
            data['YearMonth_str'],
            data['Unemployment_Rate'],
            marker='o',
            linewidth=3,
            markersize=8,
            color=colors.get(area, 'white'),
            label=area
        )

    ax.set_title(
        "Rural vs Urban Unemployment",
        fontsize=18,
        fontweight='bold'
    )

    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/2_rural_urban_comparison.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()


# ==========================================
# STATE COMPARISON
# ==========================================

def plot_state_comparison(state_avg, save_path=None):

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(18, 8)
    )

    top_states = state_avg.head(10)

    colors1 = plt.cm.plasma(
        np.linspace(0.2, 1, len(top_states))
    )

    ax1.barh(
        top_states.index,
        top_states['mean'],
        color=colors1
    )

    ax1.set_title(
        "Highest Unemployment States",
        fontweight="bold"
    )

    ax1.invert_yaxis()

    bottom_states = state_avg.tail(10)

    colors2 = plt.cm.viridis(
        np.linspace(0.2, 1, len(bottom_states))
    )

    ax2.barh(
        bottom_states.index,
        bottom_states['mean'],
        color=colors2
    )

    ax2.set_title(
        "Lowest Unemployment States",
        fontweight="bold"
    )

    ax2.invert_yaxis()

    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/3_state_comparison.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()


# ==========================================
# COVID HEATMAP
# ==========================================

def plot_covid_spike_heatmap(df, save_path=None):

    april_2020 = df[
        (df['Year'] == 2020) &
        (df['Month'] == 4)
    ]

    pivot = april_2020.pivot_table(
        index='Region',
        columns='Area',
        values='Unemployment_Rate',
        aggfunc='mean'
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        pivot,
        cmap='turbo',
        annot=True,
        fmt='.1f',
        linewidths=0.5
    )

    plt.title(
        "COVID-19 Unemployment Heatmap (April 2020)",
        fontsize=18,
        fontweight='bold'
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/4_covid_spike_heatmap.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()


# ==========================================
# SEASONAL PATTERN
# ==========================================

def plot_seasonal_pattern(monthly_pattern, save_path=None):

    months = monthly_pattern.index
    means = monthly_pattern['mean']

    colors = plt.cm.rainbow(
        np.linspace(0, 1, len(months))
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        months,
        means,
        color=colors,
        edgecolor='white',
        linewidth=2
    )

    ax.set_title(
        "Seasonal Unemployment Pattern",
        fontsize=18,
        fontweight='bold'
    )

    for bar in bars:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.5,
            f"{height:.1f}",
            ha='center'
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/5_seasonal_pattern.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()


# ==========================================
# LABOUR PARTICIPATION
# ==========================================

def plot_labour_participation_scatter(df, save_path=None):

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = {
        'Pre-COVID': '#00E676',
        'Post-COVID': '#FF1744'
    }

    for period, color in colors.items():

        data = df[df['Covid_Period'] == period]

        ax.scatter(
            data['Labour_Participation_Rate'],
            data['Unemployment_Rate'],
            color=color,
            s=100,
            alpha=0.7,
            edgecolors='white',
            label=period
        )

    ax.set_title(
        "Labour Participation vs Unemployment",
        fontsize=18,
        fontweight='bold'
    )

    ax.set_xlabel("Labour Participation Rate (%)")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(
            f"{save_path}/6_labour_participation_scatter.png",
            dpi=500,
            bbox_inches="tight"
        )

    plt.show()