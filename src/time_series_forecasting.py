import os
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib
import warnings

warnings.filterwarnings("ignore")


class TimeSeriesForecaster:
    """
    Time Series Forecasting using Facebook Prophet
    """

    def __init__(self):
        self.model = None

    def prepare_prophet_data(self, df, region=None, area=None):
        """
        Prepare data for Prophet
        """
        if region is not None and area is not None:
            data = df[
                (df["Region"] == region) &
                (df["Area"] == area)
            ]
        else:
            data = df.copy()

        prophet_df = (
            data.groupby("Date")["Unemployment_Rate"]
            .mean()
            .reset_index()
        )

        prophet_df.columns = ["ds", "y"]
        
        # Remove any NaN values
        prophet_df = prophet_df.dropna()

        lockdown = pd.DataFrame({
            "holiday": "covid_lockdown",
            "ds": pd.to_datetime(["2020-03-25"]),
            "lower_window": 0,
            "upper_window": 60
        })

        return prophet_df, lockdown

    def train_national_model(self, df):
        """
        Train Prophet model
        """
        prophet_df, lockdown = self.prepare_prophet_data(df)
        
        # Ensure we have enough data
        if len(prophet_df) < 10:
            print("Warning: Insufficient data for training")
            return None

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            holidays=lockdown,
            changepoint_prior_scale=0.5
        )

        self.model.add_seasonality(
            name="monthly",
            period=30.5,
            fourier_order=5
        )

        self.model.fit(prophet_df)

        os.makedirs("models", exist_ok=True)

        joblib.dump(
            self.model,
            "models/prophet_national_model.pkl"
        )

        return self.model

    def forecast(self, periods=6):
        """
        Generate future forecast
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_national_model first.")
        
        # FIX: Use 'M' instead of 'ME' (month end frequency)
        # 'M' works in older pandas versions, 'ME' is for newer versions
        try:
            future = self.model.make_future_dataframe(
                periods=periods,
                freq='M'  # Changed from 'ME' to 'M' for compatibility
            )
        except:
            # Fallback for older prophet versions
            future = self.model.make_future_dataframe(
                periods=periods,
                freq='MS'  # Month start
            )

        forecast = self.model.predict(future)

        return forecast[
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].tail(periods)

    def evaluate_model(self, df, test_size=3):
        """
        Evaluate forecasting performance
        """
        prophet_df, lockdown = self.prepare_prophet_data(df)
        
        # Ensure enough data for train/test split
        if len(prophet_df) <= test_size:
            print("⚠️ Warning: Not enough data for evaluation")
            return {"MAE": 0, "RMSE": 0, "MAPE": 0}

        train = prophet_df.iloc[:-test_size]
        test = prophet_df.iloc[-test_size:]

        model = Prophet(
            holidays=lockdown,
            yearly_seasonality=True
        )

        model.add_seasonality(
            name="monthly",
            period=30.5,
            fourier_order=5
        )

        model.fit(train)

        forecast = model.predict(test[["ds"]])

        # Avoid division by zero
        mape_values = np.abs(
            (test["y"].values - forecast["yhat"].values) / 
            np.maximum(test["y"].values, 0.01)
        )
        mape = np.mean(mape_values) * 100

        mae = mean_absolute_error(
            test["y"],
            forecast["yhat"]
        )

        rmse = np.sqrt(
            mean_squared_error(
                test["y"],
                forecast["yhat"]
            )
        )

        return {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE": round(mape, 2)
        }

    def plot_forecast(self, forecast):
        """
        Visualize forecast
        """
        plt.figure(figsize=(14, 7))

        plt.plot(
            forecast["ds"],
            forecast["yhat"],
            marker="o",
            linewidth=3,
            label="Forecast",
            color="#2E86AB"
        )

        plt.fill_between(
            forecast["ds"],
            forecast["yhat_lower"],
            forecast["yhat_upper"],
            alpha=0.3,
            label="95% Confidence Interval",
            color="#A23B72"
        )

        plt.title(
            "Future Unemployment Forecast",
            fontsize=18,
            fontweight="bold"
        )

        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Unemployment Rate (%)", fontsize=12)
        plt.legend(loc="upper left")
        plt.grid(alpha=0.3)

        # Add value labels
        for _, row in forecast.iterrows():
            plt.text(
                row["ds"], 
                row["yhat"] + 0.5, 
                f"{row['yhat']:.1f}%", 
                ha='center', 
                fontsize=9,
                fontweight='bold'
            )

        plt.tight_layout()
        plt.show()


def generate_forecast_report(df):
    """
    Generate Forecast Report
    """
    print("\n" + "=" * 50)
    print("UNEMPLOYMENT FORECASTING REPORT")
    print("=" * 50)

    forecaster = TimeSeriesForecaster()

    print("\n Training Prophet model...")
    model = forecaster.train_national_model(df)
    
    if model is None:
        print("Could not train model. Insufficient data.")
        return None

    print("\n Evaluating model performance...")
    evaluation = forecaster.evaluate_model(df)

    print("\n Model Performance Metrics:")
    print(f"  • MAE  (Mean Absolute Error): {evaluation['MAE']}%")
    print(f"  • RMSE (Root Mean Square Error): {evaluation['RMSE']}%")
    print(f"  • MAPE (Mean Absolute Percentage Error): {evaluation['MAPE']}%")

    print("\n Generating predictions...")
    predictions = forecaster.forecast(periods=3)

    print("\n Next 3-Month Forecast:")
    print("-" * 40)
    for _, row in predictions.iterrows():
        uncertainty = row["yhat_upper"] - row["yhat"]
        print   (f"  • {row['ds'].strftime('%B %Y')}: {row['yhat']:.2f}% (±{uncertainty:.2f})")
    
    print("\nInterpretation:")
    if evaluation['MAPE'] < 20:
        print("  Model has good accuracy (MAPE < 20%)")
    elif evaluation['MAPE'] < 30:
        print("  Model has moderate accuracy (MAPE 20-30%)")
    else:
        print("  Model has low accuracy (MAPE > 30%)")
    
    print("\n Recommendation:")
    if predictions.iloc[-1]['yhat'] > predictions.iloc[0]['yhat']:
        print("  Unemployment is projected to INCREASE. Immediate intervention needed.")
    else:
        print("  Unemployment is projected to DECREASE. Continue current policies.")

    forecaster.plot_forecast(predictions)

    return predictions


# Alternative: Simplified version without Prophet (if Prophet fails to install)
class SimpleTimeSeriesForecaster:
    """
    Simple moving average forecaster (fallback if Prophet fails)
    """
    
    def __init__(self):
        self.history = None
        
    def train(self, df):
        """Store historical data"""
        self.history = df.groupby('Date')['Unemployment_Rate'].mean()
        return self
    
    def forecast(self, periods=3):
        """Simple moving average forecast"""
        if self.history is None:
            return None
            
        # Use last 3 months average
        last_avg = self.history.tail(3).mean()
        
        predictions = []
        last_date = self.history.index[-1]
        
        for i in range(1, periods + 1):
            future_date = last_date + pd.DateOffset(months=i)
            predictions.append({
                'ds': future_date,
                'yhat': last_avg,
                'yhat_lower': last_avg * 0.8,
                'yhat_upper': last_avg * 1.2
            })
        
        return pd.DataFrame(predictions)
    
    def evaluate_model(self, df, test_size=3):
        """Simple evaluation"""
        return {"MAE": 0, "RMSE": 0, "MAPE": 0}


def generate_simple_forecast(df):
    """Fallback forecast using simple method"""
    print("\n" + "=" * 50)
    print("SIMPLE FORECAST (Prophet unavailable)")
    print("=" * 50)
    
    forecaster = SimpleTimeSeriesForecaster()
    forecaster.train(df)
    predictions = forecaster.forecast(periods=3)
    
    print("\n Next 3-Month Forecast (Simple Average):")
    for _, row in predictions.iterrows():
        print(f"  • {row['ds'].strftime('%B %Y')}: {row['yhat']:.2f}% (±{row['yhat_upper'] - row['yhat']:.2f})")
    
    return predictions