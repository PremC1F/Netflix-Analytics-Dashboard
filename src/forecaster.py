"""
Time series forecasting for streaming metrics using Prophet.

Provides 24-hour forecasts with seasonality detection and accuracy tracking.
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from collections import deque
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsForecaster:
    """
    Time series forecaster for streaming metrics.
    
    Features:
    - Prophet-based forecasting
    - 24-hour ahead predictions
    - Daily and weekly seasonality
    - Prediction intervals (80%, 95%)
    - Automatic retraining
    - Accuracy metrics (MAPE, RMSE)
    """
    
    def __init__(
        self, 
        history_hours: int = 168,  # 1 week
        retrain_interval_hours: int = 1,
        forecast_horizon_hours: int = 24
    ):
        """
        Initialize the forecaster.
        
        Args:
            history_hours: Hours of historical data to keep
            retrain_interval_hours: Retrain models every N hours
            forecast_horizon_hours: Hours to forecast ahead
        """
        self.history_hours = history_hours
        self.retrain_interval_hours = retrain_interval_hours
        self.forecast_horizon_hours = forecast_horizon_hours
        
        # Historical data storage
        self.history: Dict[str, List[Dict]] = {}
        
        # Trained models
        self.models: Dict[str, Prophet] = {}
        
        # Last training times
        self.last_train_time: Dict[str, datetime] = {}
        
        # Forecasts cache
        self.forecasts: Dict[str, pd.DataFrame] = {}
        
        # Accuracy tracking
        self.accuracy_metrics: Dict[str, Dict] = {}
        self.predictions_vs_actual: Dict[str, List[Tuple]] = {}
        
        logger.info(
            f"MetricsForecaster initialized: history={history_hours}h, "
            f"retrain_interval={retrain_interval_hours}h"
        )
    
    def get_key(self, region: str, metric_name: str) -> str:
        """Generate unique key for metric-region combination."""
        return f"{region}_{metric_name}"
    
    def add_data_point(
        self, 
        region: str, 
        metric_name: str, 
        value: float, 
        timestamp: datetime
    ):
        """
        Add a data point to historical data.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Metric value
            timestamp: Timestamp
        """
        key = self.get_key(region, metric_name)
        
        if key not in self.history:
            self.history[key] = []
        
        self.history[key].append({
            'ds': timestamp,  # Prophet requires 'ds' column
            'y': value        # Prophet requires 'y' column
        })
        
        # Keep only recent history
        cutoff_time = timestamp - timedelta(hours=self.history_hours)
        self.history[key] = [
            dp for dp in self.history[key] 
            if dp['ds'] > cutoff_time
        ]
    
    def should_retrain(self, key: str, current_time: datetime) -> bool:
        """
        Check if model should be retrained.
        
        Args:
            key: Metric-region key
            current_time: Current timestamp
            
        Returns:
            True if retraining is needed
        """
        # Need minimum data points (at least 2 days)
        if key not in self.history or len(self.history[key]) < 48 * 6:  # 6 per minute * 60 * 48
            return False
        
        # First time training
        if key not in self.last_train_time:
            return True
        
        # Check if interval passed
        time_since_training = current_time - self.last_train_time[key]
        return time_since_training >= timedelta(hours=self.retrain_interval_hours)
    
    def train_model(self, key: str, metric_name: str) -> bool:
        """
        Train Prophet model on historical data.
        
        Args:
            key: Metric-region key
            metric_name: Type of metric
            
        Returns:
            True if training succeeded
        """
        if key not in self.history or len(self.history[key]) < 100:
            logger.warning(f"Insufficient data to train {key}")
            return False
        
        try:
            # Prepare data
            df = pd.DataFrame(self.history[key])
            
            # Initialize Prophet with appropriate parameters
            model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=False,
                seasonality_mode='multiplicative',
                interval_width=0.95,
                changepoint_prior_scale=0.05
            )
            
            # Add custom seasonality for streaming patterns
            # Peak hours (8pm-11pm) pattern
            model.add_seasonality(
                name='hourly',
                period=1,
                fourier_order=8
            )
            
            # Fit model
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(df)
            
            self.models[key] = model
            self.last_train_time[key] = datetime.utcnow()
            
            logger.info(f"Trained forecasting model for {key}")
            return True
            
        except Exception as e:
            logger.error(f"Error training model for {key}: {e}")
            return False
    
    def forecast(
        self, 
        region: str, 
        metric_name: str, 
        current_time: datetime
    ) -> Optional[pd.DataFrame]:
        """
        Generate forecast for a metric.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            current_time: Current timestamp
            
        Returns:
            DataFrame with forecast or None if not available
        """
        key = self.get_key(region, metric_name)
        
        # Check if retraining needed
        if self.should_retrain(key, current_time):
            success = self.train_model(key, metric_name)
            if not success:
                return None
        
        # Check if model exists
        if key not in self.models:
            return None
        
        try:
            # Create future dataframe
            future = self.models[key].make_future_dataframe(
                periods=self.forecast_horizon_hours * 60,  # Prophet uses minutes
                freq='T',  # Minute frequency
                include_history=False
            )
            
            # Generate forecast
            forecast_df = self.models[key].predict(future)
            
            # Cache forecast
            self.forecasts[key] = forecast_df
            
            return forecast_df
            
        except Exception as e:
            logger.error(f"Error forecasting {key}: {e}")
            return None
    
    def calculate_accuracy(
        self, 
        region: str, 
        metric_name: str,
        actual_value: float,
        predicted_value: float,
        timestamp: datetime
    ) -> Dict:
        """
        Calculate forecast accuracy metrics.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            actual_value: Actual observed value
            predicted_value: Predicted value
            timestamp: Timestamp
            
        Returns:
            Accuracy metrics
        """
        key = self.get_key(region, metric_name)
        
        if key not in self.predictions_vs_actual:
            self.predictions_vs_actual[key] = []
        
        # Store prediction vs actual
        self.predictions_vs_actual[key].append((
            timestamp, predicted_value, actual_value
        ))
        
        # Keep only recent comparisons (last 24 hours)
        cutoff = timestamp - timedelta(hours=24)
        self.predictions_vs_actual[key] = [
            (ts, pred, actual) 
            for ts, pred, actual in self.predictions_vs_actual[key]
            if ts > cutoff
        ]
        
        # Calculate metrics
        if len(self.predictions_vs_actual[key]) < 10:
            return {"mape": None, "rmse": None, "samples": 0}
        
        predictions = np.array([p[1] for p in self.predictions_vs_actual[key]])
        actuals = np.array([p[2] for p in self.predictions_vs_actual[key]])
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-10))) * 100
        
        # RMSE (Root Mean Square Error)
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
        
        # MAE (Mean Absolute Error)
        mae = np.mean(np.abs(actuals - predictions))
        
        metrics = {
            "mape": round(mape, 2),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "samples": len(self.predictions_vs_actual[key])
        }
        
        self.accuracy_metrics[key] = metrics
        
        return metrics
    
    def get_forecast_at_time(
        self, 
        region: str, 
        metric_name: str, 
        target_time: datetime
    ) -> Optional[Dict]:
        """
        Get forecast value at a specific future time.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            target_time: Future time to get forecast for
            
        Returns:
            Forecast data or None
        """
        key = self.get_key(region, metric_name)
        
        if key not in self.forecasts:
            return None
        
        forecast_df = self.forecasts[key]
        
        # Find closest forecast time
        forecast_df['time_diff'] = abs(
            (forecast_df['ds'] - target_time).dt.total_seconds()
        )
        
        closest_idx = forecast_df['time_diff'].idxmin()
        forecast_row = forecast_df.loc[closest_idx]
        
        return {
            'timestamp': forecast_row['ds'],
            'predicted_value': round(forecast_row['yhat'], 2),
            'lower_bound': round(forecast_row['yhat_lower'], 2),
            'upper_bound': round(forecast_row['yhat_upper'], 2),
            'trend': round(forecast_row['trend'], 2)
        }
    
    def get_statistics(self) -> Dict:
        """
        Get forecaster statistics.
        
        Returns:
            Dictionary of statistics
        """
        total_models = len(self.models)
        
        # Calculate average accuracy
        mape_values = [
            m['mape'] for m in self.accuracy_metrics.values() 
            if m.get('mape') is not None
        ]
        avg_mape = np.mean(mape_values) if mape_values else None
        
        rmse_values = [
            m['rmse'] for m in self.accuracy_metrics.values() 
            if m.get('rmse') is not None
        ]
        avg_rmse = np.mean(rmse_values) if rmse_values else None
        
        return {
            "models_trained": total_models,
            "average_mape": round(avg_mape, 2) if avg_mape else None,
            "average_rmse": round(avg_rmse, 2) if avg_rmse else None,
            "forecasts_cached": len(self.forecasts),
            "accuracy_metrics": self.accuracy_metrics
        }


def main():
    """Test the forecaster."""
    from data_generator import StreamingDataGenerator
    
    print("Testing Metrics Forecaster")
    print("=" * 50)
    
    forecaster = MetricsForecaster(
        history_hours=2,  # Short for testing
        retrain_interval_hours=1,
        forecast_horizon_hours=1
    )
    
    generator = StreamingDataGenerator()
    
    sample_count = 0
    max_samples = 3000  # ~5 minutes of data
    
    def process_batch(batch):
        nonlocal sample_count
        
        for metric in batch:
            region = metric['region']
            metric_name = metric['metric_name']
            value = metric['value']
            timestamp = datetime.fromisoformat(metric['timestamp'])
            
            # Add data point
            forecaster.add_data_point(region, metric_name, value, timestamp)
            sample_count += 1
            
            # Try to generate forecast periodically
            if sample_count % 500 == 0:
                forecast_df = forecaster.forecast(region, metric_name, timestamp)
                
                if forecast_df is not None:
                    future_time = timestamp + timedelta(hours=1)
                    forecast = forecaster.get_forecast_at_time(
                        region, metric_name, future_time
                    )
                    
                    if forecast:
                        print(f"\n📊 Forecast for {region} - {metric_name}")
                        print(f"   Current: {value:.2f}")
                        print(f"   +1h Predicted: {forecast['predicted_value']:.2f}")
                        print(f"   Confidence: [{forecast['lower_bound']:.2f}, "
                              f"{forecast['upper_bound']:.2f}]")
            
            if sample_count >= max_samples:
                return
    
    print("\nCollecting data and generating forecasts...\n")
    generator.stream(duration_seconds=50, callback=process_batch)
    
    print("\n" + "=" * 50)
    print("Statistics:")
    stats = forecaster.get_statistics()
    print(f"  Models Trained: {stats['models_trained']}")
    print(f"  Forecasts Cached: {stats['forecasts_cached']}")
    if stats['average_mape']:
        print(f"  Average MAPE: {stats['average_mape']:.2f}%")


if __name__ == "__main__":
    main()
