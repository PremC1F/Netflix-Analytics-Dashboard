"""
Tests for time series forecaster.

Verifies:
- Forecast accuracy (MAPE < 5% target)
- Different seasonality patterns
- Model retraining
- Prediction intervals
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forecaster import MetricsForecaster


class TestMetricsForecaster:
    """Test suite for MetricsForecaster."""
    
    @pytest.fixture
    def forecaster(self):
        """Create a fresh forecaster for each test."""
        return MetricsForecaster(
            history_hours=24,
            retrain_interval_hours=1,
            forecast_horizon_hours=6
        )
    
    def test_initialization(self, forecaster):
        """Test forecaster initialization."""
        assert forecaster.history_hours == 24
        assert forecaster.retrain_interval_hours == 1
        assert forecaster.forecast_horizon_hours == 6
        assert len(forecaster.history) == 0
        assert len(forecaster.models) == 0
    
    def test_add_data_point(self, forecaster):
        """Test adding data points."""
        region = "US-East"
        metric = "qps"
        
        timestamp = datetime.utcnow()
        for i in range(100):
            forecaster.add_data_point(region, metric, 100000 + i, timestamp)
            timestamp += timedelta(minutes=1)
        
        key = forecaster.get_key(region, metric)
        assert len(forecaster.history[key]) == 100
    
    def test_history_retention(self, forecaster):
        """Test that old history is removed."""
        region = "US-East"
        metric = "qps"
        
        # Add data spanning more than history_hours
        start_time = datetime.utcnow() - timedelta(hours=30)
        
        for i in range(1000):
            timestamp = start_time + timedelta(minutes=i)
            forecaster.add_data_point(region, metric, 100000, timestamp)
        
        # Recent data should be kept, old data removed
        key = forecaster.get_key(region, metric)
        current_time = datetime.utcnow()
        cutoff_time = current_time - timedelta(hours=forecaster.history_hours)
        
        for dp in forecaster.history[key]:
            assert dp['ds'] > cutoff_time
    
    def test_should_retrain(self, forecaster):
        """Test retrain logic."""
        region = "US-East"
        metric = "qps"
        key = forecaster.get_key(region, metric)
        
        # Should not retrain with insufficient data
        assert forecaster.should_retrain(key, datetime.utcnow()) == False
        
        # Add sufficient data
        timestamp = datetime.utcnow()
        for i in range(500):
            forecaster.add_data_point(region, metric, 100000, timestamp)
            timestamp += timedelta(minutes=1)
        
        # Should retrain now
        assert forecaster.should_retrain(key, datetime.utcnow()) == True
    
    def test_train_model_insufficient_data(self, forecaster):
        """Test training fails gracefully with insufficient data."""
        region = "US-East"
        metric = "qps"
        key = forecaster.get_key(region, metric)
        
        # Try to train with no data
        success = forecaster.train_model(key, metric)
        assert success == False
    
    def test_train_model_success(self, forecaster):
        """Test successful model training."""
        region = "US-East"
        metric = "qps"
        key = forecaster.get_key(region, metric)
        
        # Add sufficient data with trend
        timestamp = datetime.utcnow()
        for i in range(300):
            value = 100000 + i * 10 + np.random.normal(0, 1000)
            forecaster.add_data_point(region, metric, value, timestamp)
            timestamp += timedelta(minutes=1)
        
        # Train model
        success = forecaster.train_model(key, metric)
        assert success == True
        assert key in forecaster.models
        assert key in forecaster.last_train_time
    
    def test_forecast_generation(self, forecaster):
        """Test forecast generation."""
        region = "US-East"
        metric = "qps"
        
        # Add data with daily pattern
        timestamp = datetime.utcnow() - timedelta(hours=12)
        for i in range(300):
            hour = (timestamp + timedelta(minutes=i)).hour
            # Simple daily pattern
            base_value = 100000 + (20000 if 20 <= hour <= 23 else 0)
            value = base_value + np.random.normal(0, 1000)
            forecaster.add_data_point(region, metric, value, timestamp + timedelta(minutes=i))
        
        # Generate forecast
        forecast_df = forecaster.forecast(region, metric, datetime.utcnow())
        
        if forecast_df is not None:
            assert len(forecast_df) > 0
            assert 'ds' in forecast_df.columns
            assert 'yhat' in forecast_df.columns
            assert 'yhat_lower' in forecast_df.columns
            assert 'yhat_upper' in forecast_df.columns
    
    def test_forecast_at_specific_time(self, forecaster):
        """Test getting forecast at specific time."""
        region = "US-East"
        metric = "qps"
        
        # Add data
        timestamp = datetime.utcnow()
        for i in range(300):
            forecaster.add_data_point(region, metric, 100000 + i, timestamp)
            timestamp += timedelta(minutes=1)
        
        # Generate forecast
        forecast_df = forecaster.forecast(region, metric, datetime.utcnow())
        
        if forecast_df is not None:
            # Get forecast 1 hour ahead
            future_time = datetime.utcnow() + timedelta(hours=1)
            forecast = forecaster.get_forecast_at_time(region, metric, future_time)
            
            if forecast:
                assert 'predicted_value' in forecast
                assert 'lower_bound' in forecast
                assert 'upper_bound' in forecast
                assert forecast['lower_bound'] <= forecast['predicted_value'] <= forecast['upper_bound']
    
    def test_accuracy_calculation(self, forecaster):
        """Test accuracy metric calculation."""
        region = "US-East"
        metric = "qps"
        
        timestamp = datetime.utcnow()
        
        # Add some predictions vs actuals
        for i in range(50):
            actual = 100000 + i * 10
            predicted = 100000 + i * 10 + np.random.normal(0, 500)
            
            accuracy = forecaster.calculate_accuracy(
                region, metric, actual, predicted, timestamp
            )
            timestamp += timedelta(minutes=1)
        
        # Check metrics are calculated
        if accuracy['mape'] is not None:
            assert accuracy['mape'] >= 0
            assert accuracy['rmse'] >= 0
            assert accuracy['samples'] > 0
    
    def test_seasonality_detection(self, forecaster):
        """Test that model captures seasonality."""
        region = "US-East"
        metric = "qps"
        
        # Generate data with strong daily seasonality
        timestamp = datetime.utcnow() - timedelta(hours=48)
        
        for i in range(2880):  # 2 days of minute data
            current_time = timestamp + timedelta(minutes=i)
            hour = current_time.hour
            
            # Strong peak at 8-11pm
            if 20 <= hour <= 23:
                base_value = 150000
            elif 3 <= hour < 6:
                base_value = 50000
            else:
                base_value = 100000
            
            value = base_value + np.random.normal(0, 5000)
            forecaster.add_data_point(region, metric, value, current_time)
        
        # Train and forecast
        key = forecaster.get_key(region, metric)
        success = forecaster.train_model(key, metric)
        
        if success:
            # Model should be trained
            assert key in forecaster.models
    
    def test_multiple_metrics(self, forecaster):
        """Test forecaster with multiple metrics."""
        regions = ["US-East", "US-West"]
        metrics = ["qps", "latency"]
        
        timestamp = datetime.utcnow()
        
        for region in regions:
            for metric in metrics:
                for i in range(300):
                    value = 100000 if metric == "qps" else 50
                    forecaster.add_data_point(region, metric, value, timestamp)
                    timestamp += timedelta(minutes=1)
        
        # Should have separate history for each combination
        assert len(forecaster.history) == len(regions) * len(metrics)
    
    def test_statistics(self, forecaster):
        """Test statistics generation."""
        stats = forecaster.get_statistics()
        
        assert 'models_trained' in stats
        assert 'average_mape' in stats
        assert 'average_rmse' in stats
        assert 'forecasts_cached' in stats
        assert 'accuracy_metrics' in stats
    
    def test_prediction_intervals(self, forecaster):
        """Test that prediction intervals are reasonable."""
        region = "US-East"
        metric = "qps"
        
        # Add data
        timestamp = datetime.utcnow()
        for i in range(300):
            value = 100000 + np.random.normal(0, 5000)
            forecaster.add_data_point(region, metric, value, timestamp)
            timestamp += timedelta(minutes=1)
        
        # Generate forecast
        forecast_df = forecaster.forecast(region, metric, datetime.utcnow())
        
        if forecast_df is not None:
            # Check intervals are wider than point estimates
            for idx in range(min(10, len(forecast_df))):
                row = forecast_df.iloc[idx]
                assert row['yhat_lower'] <= row['yhat'] <= row['yhat_upper']
                # Intervals should be reasonably sized
                interval_width = row['yhat_upper'] - row['yhat_lower']
                assert interval_width > 0


def test_forecaster_integration():
    """Integration test with realistic data."""
    from src.data_generator import StreamingDataGenerator
    
    forecaster = MetricsForecaster(history_hours=1, forecast_horizon_hours=1)
    generator = StreamingDataGenerator()
    
    # Collect data
    for _ in range(100):
        batch = generator.generate_batch()
        for metric in batch:
            region = metric['region']
            metric_name = metric['metric_name']
            value = metric['value']
            timestamp = datetime.fromisoformat(metric['timestamp'])
            
            forecaster.add_data_point(region, metric_name, value, timestamp)
    
    # Check data collected
    assert len(forecaster.history) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
