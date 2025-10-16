"""
ML-powered anomaly detection for streaming metrics.

Uses Isolation Forest with adaptive thresholding and feature engineering
to detect anomalies in real-time streaming data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from collections import deque
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, time as dt_time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    ML-powered anomaly detector using Isolation Forest.
    
    Features:
    - Sliding window approach (last 1000 points)
    - Feature engineering: rolling statistics, rate of change
    - Adaptive thresholds based on time of day
    - Per-metric and per-region models
    - False positive tracking
    """
    
    def __init__(
        self, 
        window_size: int = 1000,
        contamination: float = 0.05,
        retrain_interval: int = 100
    ):
        """
        Initialize the anomaly detector.
        
        Args:
            window_size: Number of data points to keep in sliding window
            contamination: Expected proportion of anomalies (0.05 = 5%)
            retrain_interval: Retrain model every N new samples
        """
        self.window_size = window_size
        self.contamination = contamination
        self.retrain_interval = retrain_interval
        
        # Sliding windows for each metric-region combination
        self.windows: Dict[str, deque] = {}
        
        # Isolation Forest models for each metric-region
        self.models: Dict[str, IsolationForest] = {}
        
        # Scalers for feature normalization
        self.scalers: Dict[str, StandardScaler] = {}
        
        # Tracking statistics
        self.sample_counts: Dict[str, int] = {}
        self.anomaly_counts: Dict[str, int] = {}
        self.false_positive_counts: Dict[str, int] = {}
        self.last_retrain: Dict[str, int] = {}
        
        logger.info(
            f"AnomalyDetector initialized: window={window_size}, "
            f"contamination={contamination}"
        )
    
    def get_key(self, region: str, metric_name: str) -> str:
        """Generate unique key for metric-region combination."""
        return f"{region}_{metric_name}"
    
    def get_adaptive_threshold(self, timestamp: datetime, metric_name: str) -> float:
        """
        Calculate adaptive threshold based on time of day and metric type.
        
        During peak hours (8pm-11pm), increase threshold to reduce false positives.
        
        Args:
            timestamp: Current timestamp
            metric_name: Type of metric
            
        Returns:
            Threshold multiplier
        """
        hour = timestamp.hour
        
        # Peak hours: more lenient thresholds
        if 20 <= hour <= 23:
            base_threshold = 1.3
        # Low traffic hours: stricter thresholds
        elif 3 <= hour < 6:
            base_threshold = 0.8
        # Normal hours
        else:
            base_threshold = 1.0
        
        # Adjust by metric sensitivity
        metric_sensitivity = {
            "qps": 1.2,          # More tolerance for QPS variations
            "latency": 1.0,      # Normal sensitivity
            "error_rate": 0.8,   # Stricter for errors
            "buffer_ratio": 0.9  # Stricter for buffering issues
        }
        
        return base_threshold * metric_sensitivity.get(metric_name, 1.0)
    
    def engineer_features(self, data: pd.DataFrame, metric_name: str) -> np.ndarray:
        """
        Engineer features from raw metric values.
        
        Features:
        - Raw value
        - Rolling mean (10, 50 periods)
        - Rolling std (10, 50 periods)
        - Rate of change
        - Z-score from recent mean
        - Deviation from rolling mean
        
        Args:
            data: DataFrame with 'value' column
            metric_name: Type of metric
            
        Returns:
            Feature matrix
        """
        features = []
        values = data['value'].values
        
        for i in range(len(values)):
            # Need at least 50 samples for all features
            if i < 50:
                # Use available samples
                window = values[:i+1]
            else:
                window = values[i-50:i+1]
            
            # Current value
            current_value = values[i]
            
            # Rolling statistics
            if len(window) >= 10:
                roll_mean_10 = np.mean(window[-10:])
                roll_std_10 = np.std(window[-10:])
            else:
                roll_mean_10 = np.mean(window)
                roll_std_10 = np.std(window) if len(window) > 1 else 0
            
            if len(window) >= 50:
                roll_mean_50 = np.mean(window[-50:])
                roll_std_50 = np.std(window[-50:])
            else:
                roll_mean_50 = np.mean(window)
                roll_std_50 = np.std(window) if len(window) > 1 else 0
            
            # Rate of change
            if i > 0:
                rate_of_change = (values[i] - values[i-1]) / (values[i-1] + 1e-10)
            else:
                rate_of_change = 0
            
            # Z-score from recent mean
            if roll_std_10 > 0:
                z_score = (current_value - roll_mean_10) / roll_std_10
            else:
                z_score = 0
            
            # Deviation from rolling mean
            deviation_10 = abs(current_value - roll_mean_10)
            deviation_50 = abs(current_value - roll_mean_50)
            
            feature_vector = [
                current_value,
                roll_mean_10,
                roll_std_10,
                roll_mean_50,
                roll_std_50,
                rate_of_change,
                z_score,
                deviation_10,
                deviation_50
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def train_model(self, key: str, features: np.ndarray):
        """
        Train or retrain Isolation Forest model.
        
        Args:
            key: Metric-region key
            features: Feature matrix
        """
        # Initialize scaler if needed
        if key not in self.scalers:
            self.scalers[key] = StandardScaler()
        
        # Fit scaler and transform features
        features_scaled = self.scalers[key].fit_transform(features)
        
        # Train Isolation Forest
        model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto',
            n_jobs=-1
        )
        model.fit(features_scaled)
        
        self.models[key] = model
        self.last_retrain[key] = self.sample_counts.get(key, 0)
        
        logger.info(f"Trained model for {key} with {len(features)} samples")
    
    def detect_anomaly(
        self, 
        region: str, 
        metric_name: str, 
        value: float,
        timestamp: datetime,
        true_label: Optional[bool] = None
    ) -> Tuple[float, bool, Dict]:
        """
        Detect if a metric value is anomalous.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Metric value
            timestamp: Timestamp of the metric
            true_label: True anomaly label (for tracking false positives)
            
        Returns:
            Tuple of (anomaly_score, is_anomaly, metadata)
        """
        key = self.get_key(region, metric_name)
        
        # Initialize window if needed
        if key not in self.windows:
            self.windows[key] = deque(maxlen=self.window_size)
            self.sample_counts[key] = 0
            self.anomaly_counts[key] = 0
            self.false_positive_counts[key] = 0
        
        # Add data point
        self.windows[key].append({
            'value': value,
            'timestamp': timestamp
        })
        self.sample_counts[key] += 1
        
        # Need minimum samples before detection
        if len(self.windows[key]) < 100:
            return 0.0, False, {
                "reason": "insufficient_data",
                "samples": len(self.windows[key])
            }
        
        # Convert to DataFrame
        df = pd.DataFrame(list(self.windows[key]))
        
        # Engineer features
        features = self.engineer_features(df, metric_name)
        
        # Train model if needed
        if key not in self.models or \
           (self.sample_counts[key] - self.last_retrain.get(key, 0)) >= self.retrain_interval:
            self.train_model(key, features)
        
        # Get latest feature vector
        latest_features = features[-1:].reshape(1, -1)
        
        # Scale features
        latest_features_scaled = self.scalers[key].transform(latest_features)
        
        # Predict anomaly score
        anomaly_score = -self.models[key].score_samples(latest_features_scaled)[0]
        prediction = self.models[key].predict(latest_features_scaled)[0]
        
        # Apply adaptive threshold
        threshold_multiplier = self.get_adaptive_threshold(timestamp, metric_name)
        
        # Decision function: -1 is anomaly, 1 is normal
        is_anomaly = prediction == -1
        
        # Adjust based on adaptive threshold
        # Higher threshold = fewer anomalies
        if is_anomaly and anomaly_score < (0.5 * threshold_multiplier):
            is_anomaly = False
        
        # Track statistics
        if is_anomaly:
            self.anomaly_counts[key] += 1
        
        # Track false positives if true label provided
        if true_label is not None and is_anomaly and not true_label:
            self.false_positive_counts[key] += 1
        
        # Calculate false positive rate
        total_anomalies = self.anomaly_counts[key]
        false_positives = self.false_positive_counts[key]
        fp_rate = (false_positives / total_anomalies) if total_anomalies > 0 else 0.0
        
        metadata = {
            "anomaly_score": round(anomaly_score, 4),
            "threshold_multiplier": round(threshold_multiplier, 2),
            "samples_seen": self.sample_counts[key],
            "total_anomalies": total_anomalies,
            "false_positive_rate": round(fp_rate, 4),
            "model_age": self.sample_counts[key] - self.last_retrain.get(key, 0)
        }
        
        return anomaly_score, is_anomaly, metadata
    
    def get_statistics(self) -> Dict:
        """
        Get detector statistics across all metrics.
        
        Returns:
            Dictionary of statistics
        """
        total_samples = sum(self.sample_counts.values())
        total_anomalies = sum(self.anomaly_counts.values())
        total_false_positives = sum(self.false_positive_counts.values())
        
        overall_fp_rate = (
            total_false_positives / total_anomalies 
            if total_anomalies > 0 else 0.0
        )
        
        # Per-key statistics
        key_stats = {}
        for key in self.sample_counts.keys():
            samples = self.sample_counts[key]
            anomalies = self.anomaly_counts[key]
            fps = self.false_positive_counts[key]
            
            key_stats[key] = {
                "samples": samples,
                "anomalies": anomalies,
                "anomaly_rate": anomalies / samples if samples > 0 else 0,
                "false_positives": fps,
                "fp_rate": fps / anomalies if anomalies > 0 else 0
            }
        
        return {
            "total_samples": total_samples,
            "total_anomalies": total_anomalies,
            "total_false_positives": total_false_positives,
            "overall_fp_rate": round(overall_fp_rate, 4),
            "models_trained": len(self.models),
            "key_statistics": key_stats
        }
    
    def reset(self):
        """Reset all detector state."""
        self.windows.clear()
        self.models.clear()
        self.scalers.clear()
        self.sample_counts.clear()
        self.anomaly_counts.clear()
        self.false_positive_counts.clear()
        self.last_retrain.clear()
        logger.info("AnomalyDetector reset")


def main():
    """Test the anomaly detector."""
    from data_generator import StreamingDataGenerator
    
    print("Testing Anomaly Detector")
    print("=" * 50)
    
    detector = AnomalyDetector(window_size=1000, contamination=0.05)
    generator = StreamingDataGenerator(anomaly_rate=0.1)  # Higher rate for testing
    
    def process_batch(batch):
        for metric in batch:
            region = metric['region']
            metric_name = metric['metric_name']
            value = metric['value']
            timestamp = datetime.fromisoformat(metric['timestamp'])
            true_label = metric.get('is_anomaly', None)
            
            score, is_anomaly, metadata = detector.detect_anomaly(
                region, metric_name, value, timestamp, true_label
            )
            
            if is_anomaly:
                print(f"\n⚠️  ANOMALY DETECTED!")
                print(f"   Region: {region}, Metric: {metric_name}")
                print(f"   Value: {value}, Score: {score:.4f}")
                print(f"   FP Rate: {metadata['false_positive_rate']:.2%}")
    
    print("\nProcessing metrics for 30 seconds...\n")
    generator.stream(duration_seconds=30, callback=process_batch)
    
    print("\n" + "=" * 50)
    print("Statistics:")
    stats = detector.get_statistics()
    print(f"  Total Samples: {stats['total_samples']:,}")
    print(f"  Total Anomalies: {stats['total_anomalies']}")
    print(f"  False Positive Rate: {stats['overall_fp_rate']:.2%}")
    print(f"  Models Trained: {stats['models_trained']}")


if __name__ == "__main__":
    main()
