import pandas as pd
import numpy as np
from datetime import datetime

def preprocess_demand_data(df, datetime_col='timestamp', target_col='demand'):
    """
    Preprocess demand data for time-series forecasting.

    This function performs comprehensive data cleaning and feature engineering
    for time-series demand forecasting. It handles missing values, creates
    time-based features, generates lag features, and creates rolling statistics.

    Args:
        df (pd.DataFrame): Input dataframe containing demand data
        datetime_col (str): Name of the datetime column (default: 'timestamp')
        target_col (str): Name of the target demand column (default: 'demand')

    Returns:
        pd.DataFrame: Processed dataframe ready for forecasting

    Raises:
        ValueError: If input data is empty or required columns are missing
    """
    # Validate input data
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in input data")
    if datetime_col not in df.columns and datetime_col not in df.index.names:
        raise ValueError(f"Datetime column '{datetime_col}' not found in input data")

    # Convert to datetime and set as index
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df.set_index(datetime_col, inplace=True)

    # Keep datetime index for better time-series handling
    df['datetime_str'] = df.index.astype(str)
    df['original_index'] = df.index

    # Convert all columns to numeric types
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Handle missing values in target column
    df[target_col] = df[target_col].ffill().bfill()

    # Create time-based features
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['year'] = df.index.year

    # Remove original datetime column if it exists
    if 'timestamp' in df.columns:
        df.drop(columns=['timestamp'], inplace=True)

    # Create lag features (memory efficient)
    if len(df) >= 3:
        for lag in [1, 2, 3]:
            df[f'lag_{lag}'] = df[target_col].shift(lag)
    else:
        # Handle small datasets
        df['lag_1'] = df[target_col].shift(1).fillna(0)
        df['lag_2'] = df[target_col].shift(2).fillna(0)
        df['lag_3'] = df[target_col].shift(3).fillna(0)

    # Create rolling statistics
    if len(df) >= 3:
        df['rolling_mean_3'] = df[target_col].rolling(window=3).mean()
        df['rolling_std_3'] = df[target_col].rolling(window=3).std()
    else:
        df['rolling_mean_3'] = df[target_col].mean()
        df['rolling_std_3'] = df[target_col].std()

    # Fill NaN values from lag and rolling features
    df['lag_1'] = df['lag_1'].fillna(df[target_col].mean())
    df['lag_2'] = df['lag_2'].fillna(df[target_col].mean())
    df['lag_3'] = df['lag_3'].fillna(df[target_col].mean())
    df['rolling_mean_3'] = df['rolling_mean_3'].fillna(df[target_col].mean())
    df['rolling_std_3'] = df['rolling_std_3'].fillna(0)

    # Drop non-numeric columns that XGBoost cannot handle
    columns_to_drop = ['datetime_str', 'original_index']
    for col in columns_to_drop:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Validate final DataFrame
    if df.empty:
        raise ValueError("DataFrame is empty after preprocessing. Input data may be insufficient.")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found after preprocessing")

    return df

def create_train_test_split(df, target_col='demand', test_size=0.2):
    """
    Create train-test split for time-series data.

    This function splits the data into training and testing sets while
    maintaining the time-series order. It's optimized for Pentium processors
    with memory-efficient operations.

    Args:
        df (pd.DataFrame): Input dataframe with time-series data
        target_col (str): Name of the target demand column (default: 'demand')
        test_size (float): Proportion of data to use for testing (default: 0.2)

    Returns:
        tuple: X_train, X_test, y_train, y_test dataframes
    """
    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test = test.drop(columns=[target_col])
    y_test = test[target_col]

    return X_train, X_test, y_train, y_test

def add_geospatial_features(df, location_col=None):
    """
    Add geospatial-based demand patterns (simulated zones).
    In production, use real lat/lon data with clustering.
    """
    if location_col and location_col in df.columns:
        # Create zone-based demand multipliers
        df['zone_id'] = pd.factorize(df[location_col])[0]
        df['zone_demand_factor'] = df.groupby('zone_id')[target_col].transform('mean') / df[target_col].mean()
    return df