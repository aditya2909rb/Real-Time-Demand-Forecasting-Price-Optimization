class Config:
    """Configuration settings for the demand forecasting system."""
    
    # Model settings
    model_type = 'xgboost'
    n_estimators = 100
    
    # Data settings
    data_file = 'sample_data.csv'
    datetime_col = 'timestamp'
    target_col = 'demand'
    train_test_split = 0.2
    
    # Pricing settings
    base_price = 15.0
    price_sensitivity = 0.5
    demand_elasticity = 1.2
    
    # Simulation settings
    simulation_hours = 24
    capacity = 100
    
    # Logging settings
    log_level = 'INFO'
    log_file = 'demand_forecasting.log'
    
    # Advanced features
    enable_lstm = False
    enable_geospatial = False
    confidence_level = 0.95
    backtest_periods = 10
    
    # Model ensemble
    use_ensemble = False
    ensemble_weights = {'xgboost': 0.5, 'prophet': 0.3, 'lstm': 0.2}

config = Config()