import pandas as pd
import numpy as np
import logging
from config import config
from data_preprocessing import preprocess_demand_data, create_train_test_split
from forecasting_model import DemandForecastingModel
from pricing_algorithm import DynamicPricingAlgorithm
import matplotlib.pyplot as plt
from advanced_metrics import AdvancedMetrics

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.log_file),
        logging.StreamHandler()
    ]
)

class DemandForecastingSystem:
    def __init__(self, model_type='xgboost', base_price=10.0):
        """
        Initialize the complete demand forecasting and pricing system.
        Optimized for Pentium processors with efficient resource usage.
        """
        self.forecasting_model = DemandForecastingModel(model_type=model_type)
        self.pricing_algorithm = DynamicPricingAlgorithm(base_price=base_price)
        self.history = []

    def load_data(self, file_path, datetime_col='timestamp', target_col='demand'):
        """
        Load and preprocess data from CSV file.
        """
        df = pd.read_csv(file_path)
        processed_df = preprocess_demand_data(df, datetime_col, target_col)
        return processed_df

    def train_system(self, df, target_col='demand', test_size=0.2):
        """
        Train both forecasting and pricing models.
        """
        X_train, X_test, y_train, y_test = create_train_test_split(
            df, target_col, test_size
        )

        # Train forecasting model
        self.forecasting_model.train(X_train, y_train)

        # Evaluate model with advanced metrics
        y_pred = self.forecasting_model.predict(X_test)
        metrics = self.forecasting_model.evaluate(y_test, y_pred)
        
        # Print advanced metrics report
        advanced_metrics = AdvancedMetrics.print_metrics_report(
            y_test, y_pred, 
            base_price=config.base_price,
            model_name=config.model_type.upper()
        )

        print(f"Model Performance:")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  RMSE: {metrics['rmse']:.2f}")

        return X_train, X_test, y_train, y_test, y_pred

    def make_recommendations(self, df, hour, day_of_week, capacity=100):
        """
        Make price recommendations based on current conditions.
        """
        # Get latest data - exclude target column
        latest_data = df.iloc[-1:].drop(columns=['demand'])

        # Forecast future demand - exclude target column
        forecast_df = df.drop(columns=['demand'])
        forecasted_demand = self.forecasting_model.forecast_future(
            forecast_df, periods=24
        )[0]

        # Get current demand
        current_demand = df['demand'].iloc[-1]

        # Get price recommendations
        recommendations = self.pricing_algorithm.get_price_recommendations(
            forecasted_demand,
            current_demand,
            capacity,
            hour,
            day_of_week
        )

        # Store history
        self.history.append({
            'timestamp': df.index[-1],
            'current_demand': current_demand,
            'forecasted_demand': forecasted_demand,
            'recommended_price': recommendations['recommended_price'],
            'optimal_price': recommendations['optimal_price'],
            'time_adjusted_price': recommendations['time_adjusted_price']
        })

        return recommendations

    def visualize_results(self, y_test, y_pred):
        """
        Visualize forecasting results.
        """
        plt.figure(figsize=(12, 6))
        plt.plot(y_test, label='Actual Demand', alpha=0.7)
        plt.plot(y_pred, label='Predicted Demand', alpha=0.7)
        plt.title('Demand Forecasting Results')
        plt.xlabel('Time')
        plt.ylabel('Demand')
        plt.legend()
        plt.grid(True)
        plt.show()

    def run_simulation(self, df, hours=24):
        """
        Run simulation for next 'hours' hours.
        """
        print("Starting simulation...")
        results = []

        for hour in range(hours):
            current_hour = df.index[-1].hour
            current_day = df.index[-1].dayofweek

            recommendations = self.make_recommendations(
                df, current_hour, current_day
            )

            print(f"\nHour {hour + 1}:")
            print(f"  Recommended Price: ${recommendations['recommended_price']:.2f}")
            print(f"  Forecasted Demand: {recommendations.get('forecasted_demand', 'N/A')}")

            results.append(recommendations)

        return results

def main():
    """
    Main function to run the demand forecasting and pricing system.

    This function initializes the complete system, loads data, trains models,
    and runs a 24-hour simulation to generate price recommendations.

    Returns:
        None
    """
    logger = logging.getLogger(__name__)

    # Initialize system
    system = DemandForecastingSystem(
        model_type=config.model_type,
        base_price=config.base_price
    )
    logger.info(f"DemandForecastingSystem initialized with {config.model_type} model")

    # Load sample data (replace with actual data path)
    # Sample data format: timestamp, demand
    try:
        df = system.load_data(
            config.data_file,
            datetime_col=config.datetime_col,
            target_col=config.target_col
        )
        logger.info(f"Data loaded successfully from {config.data_file}")
    except FileNotFoundError:
        logger.warning(f"{config.data_file} not found. Generating synthetic data...")
        data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=1000, freq='h'),
            'demand': np.random.poisson(lam=50, size=1000) +
                      np.random.normal(0, 10, 1000)
        }
        df = pd.DataFrame(data)
        logger.info("Synthetic data generated successfully")
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return

    # Validate and preprocess the data
    try:
        if df.empty:
            raise ValueError("Dataframe is empty after loading data")
        if 'demand' not in df.columns:
            raise ValueError("Target column 'demand' not found in data")
        logger.info("Data validation successful")
    except Exception as e:
        logger.error(f"Data validation error: {e}")
        return

    # Train system
    logger.info("Starting system training...")
    try:
        X_train, X_test, y_train, y_test, y_pred = system.train_system(
            df,
            target_col=config.target_col,
            test_size=config.train_test_split
        )
        logger.info("System training completed successfully")
    except Exception as e:
        logger.error(f"Error during training: {e}")
        return

    # Visualize results
    try:
        system.visualize_results(y_test, y_pred)
        logger.info("Results visualization completed")
    except Exception as e:
        logger.error(f"Error during visualization: {e}")

    # Run simulation for next 24 hours
    logger.info(f"Starting {config.simulation_hours}-hour simulation...")
    try:
        simulation_results = system.run_simulation(df, hours=config.simulation_hours)
        logger.info(f"Simulation completed. Generated {len(simulation_results)} recommendations")
    except Exception as e:
        logger.error(f"Error during simulation: {e}")
        simulation_results = []

    logger.info("Simulation complete!")
    logger.info("Price recommendations stored in system.history")
    if simulation_results:
        logger.info(f"Generated {len(simulation_results)} price recommendations")
    else:
        logger.warning("No recommendations generated due to errors")

if __name__ == "__main__":
    main()