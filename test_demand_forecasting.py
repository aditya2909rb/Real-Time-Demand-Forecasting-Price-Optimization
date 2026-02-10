import unittest
import pandas as pd
import numpy as np
from data_preprocessing import preprocess_demand_data, create_train_test_split
from forecasting_model import DemandForecastingModel
from pricing_algorithm import DynamicPricingAlgorithm

class TestDataPreprocessing(unittest.TestCase):
    def setUp(self):
        self.data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=100, freq='h'),
            'demand': np.random.poisson(lam=50, size=100),
            'other_col': np.random.normal(0, 1, 100)
        }
        self.df = pd.DataFrame(self.data)

    def test_preprocess_demand_data(self):
        processed_df = preprocess_demand_data(self.df)
        self.assertGreater(len(processed_df), 0)
        self.assertIn('hour', processed_df.columns)
        self.assertIn('day_of_week', processed_df.columns)
        self.assertIn('lag_1', processed_df.columns)
        self.assertIn('lag_2', processed_df.columns)
        self.assertIn('lag_3', processed_df.columns)
        self.assertIn('rolling_mean_3', processed_df.columns)
        self.assertIn('rolling_std_3', processed_df.columns)

    def test_create_train_test_split(self):
        X_train, X_test, y_train, y_test = create_train_test_split(self.df)
        self.assertEqual(len(X_train), 80)  # 80% train
        self.assertEqual(len(X_test), 20)   # 20% test
        self.assertEqual(len(y_train), 80)
        self.assertEqual(len(y_test), 20)

class TestForecastingModel(unittest.TestCase):
    def setUp(self):
        self.data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=100, freq='h'),
            'demand': np.random.poisson(lam=50, size=100)
        }
        self.df = pd.DataFrame(self.data)
        self.processed_df = preprocess_demand_data(self.df)
        self.model = DemandForecastingModel(model_type='xgboost')

    def test_train_predict(self):
        X_train, X_test, y_train, y_test = create_train_test_split(self.processed_df)
        self.model.train(X_train, y_train)
        predictions = self.model.predict(X_test)
        self.assertEqual(len(predictions), len(y_test))

    def test_evaluate(self):
        X_train, X_test, y_train, y_test = create_train_test_split(self.processed_df)
        self.model.train(X_train, y_train)
        y_pred = self.model.predict(X_test)
        metrics = self.model.evaluate(y_test, y_pred)
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)
        self.assertGreater(metrics['mae'], 0)
        self.assertGreater(metrics['rmse'], 0)

    def test_forecast_future(self):
        X_train, X_test, y_train, y_test = create_train_test_split(self.processed_df)
        # Train model first before forecasting
        self.model.train(X_train, y_train)
        forecasts = self.model.forecast_future(X_train, periods=24)
        self.assertEqual(len(forecasts), 24)

class TestPricingAlgorithm(unittest.TestCase):
    def setUp(self):
        self.pricing = DynamicPricingAlgorithm(base_price=15.0)

    def test_calculate_optimal_price(self):
        optimal_price = self.pricing.calculate_optimal_price(
            forecasted_demand=100,
            current_demand=50,
            capacity=200
        )
        self.assertGreater(optimal_price, 0)
        self.assertLess(optimal_price, 30)  # Should be within reasonable bounds

    def test_adjust_price_for_time(self):
        # Test morning peak
        morning_price = self.pricing.adjust_price_for_time(hour=8, day_of_week=1)
        self.assertGreater(morning_price, self.pricing.current_price * 1.0)

        # Test evening peak
        evening_price = self.pricing.adjust_price_for_time(hour=18, day_of_week=1)
        self.assertGreater(evening_price, self.pricing.current_price * 1.0)

        # Test weekend
        weekend_price = self.pricing.adjust_price_for_time(hour=12, day_of_week=5)
        self.assertGreater(weekend_price, self.pricing.current_price * 0.9)

        # Test off-peak
        offpeak_price = self.pricing.adjust_price_for_time(hour=3, day_of_week=2)
        self.assertGreater(offpeak_price, 0)

    def test_get_price_recommendations(self):
        recommendations = self.pricing.get_price_recommendations(
            forecasted_demand=100,
            current_demand=50,
            capacity=200,
            hour=12,
            day_of_week=1
        )
        self.assertIn('optimal_price', recommendations)
        self.assertIn('time_adjusted_price', recommendations)
        self.assertIn('recommended_price', recommendations)
        self.assertIn('price_sensitivity', recommendations)
        self.assertIn('demand_elasticity', recommendations)

if __name__ == '__main__':
    unittest.main()