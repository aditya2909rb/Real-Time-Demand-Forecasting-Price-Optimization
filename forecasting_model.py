import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging

# Suppress Prophet warnings
logging.getLogger('prophet').setLevel(logging.WARNING)

class DemandForecastingModel:
    def __init__(self, model_type='xgboost', n_estimators=100):
        """
        Initialize demand forecasting model.

        This class provides time-series demand forecasting using either XGBoost
        or Prophet models, optimized for Pentium processors with efficient algorithms.

        Args:
            model_type (str): Type of forecasting model ('xgboost' or 'prophet')
            n_estimators (int): Number of estimators for XGBoost (default: 100)
        """
        self.model_type = model_type
        self.n_estimators = n_estimators

        if model_type == 'xgboost':
            self.model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=6,
                learning_rate=0.1,
                n_jobs=1,  # Single thread for Pentium compatibility
                enable_categorical=True  # Enable categorical for string features
            )
        elif model_type == 'prophet':
            self.model = Prophet(
                seasonality_mode='multiplicative',
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=False
            )

    def train(self, X_train, y_train):
        """
        Train the forecasting model.

        Trains the selected forecasting model (XGBoost or Prophet) using the
        provided training data. For Prophet, converts the data to the required format.

        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target values
        """
        if self.model_type == 'xgboost':
            self.model.fit(X_train, y_train)
        elif self.model_type == 'prophet':
            # Convert to Prophet format
            df = pd.DataFrame({'y': y_train.values})
            df['ds'] = pd.to_datetime(X_train.index)
            df = df[['ds', 'y']].reset_index(drop=True)
            with logging.getLogger('prophet').disabled:
                self.model.fit(df)

    def predict(self, X_test):
        """
        Make predictions using the trained model.

        Generates predictions for the test data using the trained model.
        Handles both XGBoost and Prophet model types.

        Args:
            X_test (pd.DataFrame): Test features

        Returns:
            np.array: Predicted values
        """
        if self.model_type == 'xgboost':
            return self.model.predict(X_test)
        elif self.model_type == 'prophet':
            future = pd.DataFrame({'ds': X_test.index})
            forecast = self.model.predict(future)
            return forecast['yhat'].values

    def evaluate(self, y_true, y_pred):
        """
        Evaluate model performance.

        Calculates performance metrics for the model predictions.

        Args:
            y_true (pd.Series): Actual target values
            y_pred (np.array): Predicted values

        Returns:
            dict: Dictionary containing 'mae' and 'rmse' metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return {'mae': mae, 'rmse': rmse}

    def forecast_future(self, X_train, periods=24):
        """
        Forecast future demand for next 'periods' hours.

        Generates future demand forecasts using the trained model. For XGBoost,
        uses a recursive approach with lag features. For Prophet, uses the built-in
        forecasting capabilities.

        Args:
            X_train (pd.DataFrame): Training features (used for XGBoost)
            periods (int): Number of future periods to forecast (default: 24)

        Returns:
            np.array: Array of forecasted values
        """
        if self.model_type == 'xgboost':
            # Use last available data for forecasting
            last_data = X_train.iloc[-1:].copy()
            forecasts = []

            for _ in range(periods):
                pred = self.predict(last_data)[0]
                forecasts.append(pred)

                # Update last_data with prediction
                new_row = last_data.iloc[0].copy()
                new_row['lag_1'] = pred
                new_row['lag_2'] = new_row['lag_1']
                new_row['lag_3'] = new_row['lag_2']
                new_row['rolling_mean_3'] = (new_row['lag_1'] + new_row['lag_2'] + new_row['lag_3']) / 3
                new_row['rolling_std_3'] = 0

                last_data = pd.DataFrame([new_row])

            return np.array(forecasts)

        elif self.model_type == 'prophet':
            future = self.model.make_future_dataframe(periods=periods, freq='H')
            forecast = self.model.predict(future)
            return forecast['yhat'].values[-periods:]