import numpy as np
from sklearn.metrics import mean_absolute_percentage_error

class AdvancedMetrics:
    """
    Calculate advanced forecasting metrics for comprehensive model evaluation.
    Demonstrates expertise in time-series analysis and business impact measurement.
    """
    
    @staticmethod
    def calculate_all_metrics(y_true, y_pred, base_price=15.0):
        """
        Calculate comprehensive set of metrics for demand forecasting models.
        
        Args:
            y_true (pd.Series): Actual demand values
            y_pred (np.array): Predicted demand values
            base_price (float): Base price for revenue calculation
            
        Returns:
            dict: Dictionary containing all calculated metrics
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Basic error metrics
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mape = mean_absolute_percentage_error(y_true, y_pred)
        
        # Directional Accuracy
        actual_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        directional_accuracy = np.mean(actual_direction == pred_direction) * 100
        
        # Mean Directional Accuracy
        mda = np.mean(np.abs(actual_direction.astype(int) - pred_direction.astype(int))) * 100
        
        # Revenue impact analysis
        actual_cost = np.sum(y_true * base_price)
        pred_cost = np.sum(y_pred * base_price)
        revenue_accuracy = (1 - abs(actual_cost - pred_cost) / actual_cost) * 100 if actual_cost > 0 else 0
        
        # Bias analysis
        bias = np.mean(y_pred - y_true)
        bias_pct = (bias / np.mean(y_true) * 100) if np.mean(y_true) > 0 else 0
        
        # Peak demand accuracy
        peak_actual = np.max(y_true)
        peak_pred = np.max(y_pred)
        peak_accuracy = (1 - abs(peak_pred - peak_actual) / peak_actual) * 100 if peak_actual > 0 else 0
        
        # Trough demand accuracy
        trough_actual = np.min(y_true)
        trough_pred = np.min(y_pred)
        trough_accuracy = (1 - abs(trough_pred - trough_actual) / trough_actual) * 100 if trough_actual > 0 else 0
        
        return {
            'MAE': round(mae, 2),
            'RMSE': round(rmse, 2),
            'MAPE_%': round(mape, 2),
            'Directional_Accuracy_%': round(directional_accuracy, 2),
            'Mean_Directional_Accuracy_%': round(mda, 2),
            'Revenue_Accuracy_%': round(revenue_accuracy, 2),
            'Bias': round(bias, 2),
            'Bias_%': round(bias_pct, 2),
            'Peak_Accuracy_%': round(peak_accuracy, 2),
            'Trough_Accuracy_%': round(trough_accuracy, 2)
        }
    
    @staticmethod
    def print_metrics_report(y_true, y_pred, base_price=15.0, model_name='Model'):
        """
        Print formatted metrics report for model evaluation.
        """
        metrics = AdvancedMetrics.calculate_all_metrics(y_true, y_pred, base_price)
        
        print(f"\n{'='*60}")
        print(f"Advanced Metrics Report - {model_name}")
        print(f"{'='*60}")
        
        print(f"\nError Metrics:")
        print(f"  MAE (Mean Absolute Error):        {metrics['MAE']}")
        print(f"  RMSE (Root Mean Squared Error):   {metrics['RMSE']}")
        print(f"  MAPE (Mean Absolute % Error):     {metrics['MAPE_%']}%")
        
        print(f"\nAccuracy Metrics:")
        print(f"  Directional Accuracy:             {metrics['Directional_Accuracy_%']}%")
        print(f"  Mean Directional Accuracy:        {metrics['Mean_Directional_Accuracy_%']}%")
        print(f"  Revenue Accuracy:                 {metrics['Revenue_Accuracy_%']}%")
        
        print(f"\nBias Analysis:")
        print(f"  Bias (units):                     {metrics['Bias']}")
        print(f"  Bias (%):                         {metrics['Bias_%']}%")
        
        print(f"\nExtreme Value Accuracy:")
        print(f"  Peak Demand Accuracy:             {metrics['Peak_Accuracy_%']}%")
        print(f"  Trough Demand Accuracy:           {metrics['Trough_Accuracy_%']}%")
        
        print(f"{'='*60}\n")
        
        return metrics
    
    @staticmethod
    def compare_models(y_true, models_predictions, base_price=15.0):
        """
        Compare multiple models side by side.
        """
        import pandas as pd
        
        results = {}
        for model_name, y_pred in models_predictions.items():
            results[model_name] = AdvancedMetrics.calculate_all_metrics(
                y_true, y_pred, base_price
            )
        
        df_comparison = pd.DataFrame(results).T
        return df_comparison
