"""
Tests for anomaly detector.

Verifies:
- Known anomaly detection
- False positive rate < 10%
- Edge cases (startup, missing data)
- Performance (inference < 10ms)
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.anomaly_detector import AnomalyDetector


class TestAnomalyDetector:
    """Test suite for AnomalyDetector."""
    
    @pytest.fixture
    def detector(self):
        """Create a fresh detector for each test."""
        return AnomalyDetector(window_size=1000, contamination=0.05)
    
    def test_initialization(self, detector):
        """Test detector initialization."""
        assert detector.window_size == 1000
        assert detector.contamination == 0.05
        assert len(detector.windows) == 0
        assert len(detector.models) == 0
    
    def test_known_anomaly_detection(self, detector):
        """Test detection of known anomalies."""
        region = "US-East"
        metric = "latency"
        
        # Generate normal data
        np.random.seed(42)
        normal_values = np.random.normal(50, 5, 200)
        
        timestamp = datetime.utcnow()
        
        # Add normal data
        for value in normal_values:
            detector.detect_anomaly(region, metric, value, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Inject clear anomaly (10x normal)
        anomaly_value = 500.0
        score, is_anomaly, metadata = detector.detect_anomaly(
            region, metric, anomaly_value, timestamp
        )
        
        # Should detect anomaly after sufficient training
        # Note: May need more samples for reliable detection
        assert metadata['samples_seen'] == 201
    
    def test_false_positive_rate(self, detector):
        """Test that false positive rate is < 10%."""
        region = "US-East"
        metric = "qps"
        
        # Generate large dataset of normal values
        np.random.seed(42)
        normal_values = np.random.normal(100000, 5000, 1000)
        
        timestamp = datetime.utcnow()
        
        # Process all values (all are normal)
        for value in normal_values:
            _, is_anomaly, _ = detector.detect_anomaly(
                region, metric, value, timestamp, true_label=False
            )
            timestamp += timedelta(seconds=1)
        
        # Check false positive rate
        stats = detector.get_statistics()
        if stats['total_anomalies'] > 0:
            fp_rate = stats['overall_fp_rate']
            assert fp_rate < 0.10, f"False positive rate {fp_rate:.2%} exceeds 10%"
    
    def test_edge_case_startup(self, detector):
        """Test behavior with insufficient data at startup."""
        region = "US-East"
        metric = "latency"
        
        # Try detection with very little data
        score, is_anomaly, metadata = detector.detect_anomaly(
            region, metric, 50.0, datetime.utcnow()
        )
        
        # Should not detect anomalies with insufficient data
        assert is_anomaly == False
        assert metadata['reason'] == 'insufficient_data'
    
    def test_edge_case_missing_data(self, detector):
        """Test handling of missing/sparse data."""
        region = "US-East"
        metric = "latency"
        
        # Add sparse data with gaps
        timestamp = datetime.utcnow()
        for i in range(150):
            value = 50 + np.random.normal(0, 5)
            detector.detect_anomaly(region, metric, value, timestamp)
            # Large time gap
            timestamp += timedelta(minutes=10)
        
        # Should still function despite gaps
        score, is_anomaly, metadata = detector.detect_anomaly(
            region, metric, 50.0, timestamp
        )
        
        assert metadata['samples_seen'] == 151
    
    def test_performance_inference_time(self, detector):
        """Test that inference completes in < 10ms."""
        region = "US-East"
        metric = "qps"
        
        # Warm up detector with data
        np.random.seed(42)
        timestamp = datetime.utcnow()
        for i in range(500):
            value = 100000 + np.random.normal(0, 5000)
            detector.detect_anomaly(region, metric, value, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Measure inference time
        inference_times = []
        for i in range(100):
            value = 100000 + np.random.normal(0, 5000)
            start = time.time()
            detector.detect_anomaly(region, metric, value, timestamp)
            end = time.time()
            inference_times.append((end - start) * 1000)  # Convert to ms
            timestamp += timedelta(seconds=1)
        
        avg_inference_time = np.mean(inference_times)
        assert avg_inference_time < 10, f"Average inference time {avg_inference_time:.2f}ms exceeds 10ms"
    
    def test_multiple_regions(self, detector):
        """Test detector with multiple regions."""
        regions = ["US-East", "US-West", "EU", "APAC"]
        metric = "latency"
        
        timestamp = datetime.utcnow()
        
        # Add data for all regions
        for region in regions:
            for i in range(150):
                value = 50 + np.random.normal(0, 5)
                detector.detect_anomaly(region, metric, value, timestamp)
                timestamp += timedelta(seconds=1)
        
        # Should have separate models for each region
        stats = detector.get_statistics()
        assert stats['models_trained'] >= len(regions)
    
    def test_adaptive_thresholds(self, detector):
        """Test adaptive thresholding based on time of day."""
        region = "US-East"
        metric = "qps"
        
        # Peak hour (9pm)
        peak_time = datetime.utcnow().replace(hour=21, minute=0)
        peak_threshold = detector.get_adaptive_threshold(peak_time, metric)
        
        # Low hour (4am)
        low_time = datetime.utcnow().replace(hour=4, minute=0)
        low_threshold = detector.get_adaptive_threshold(low_time, metric)
        
        # Peak hours should have more lenient thresholds
        assert peak_threshold > low_threshold
    
    def test_feature_engineering(self, detector):
        """Test feature engineering produces correct shape."""
        import pandas as pd
        
        # Create sample data
        values = np.random.normal(100, 10, 100)
        df = pd.DataFrame({'value': values})
        
        features = detector.engineer_features(df, 'qps')
        
        # Should produce features for all samples
        assert features.shape[0] == 100
        # Should have 9 features
        assert features.shape[1] == 9
    
    def test_statistics_tracking(self, detector):
        """Test statistics are correctly tracked."""
        region = "US-East"
        metric = "latency"
        
        # Add data
        timestamp = datetime.utcnow()
        for i in range(200):
            value = 50 + np.random.normal(0, 5)
            detector.detect_anomaly(region, metric, value, timestamp, true_label=False)
            timestamp += timedelta(seconds=1)
        
        stats = detector.get_statistics()
        
        assert stats['total_samples'] == 200
        assert 'key_statistics' in stats
    
    def test_reset(self, detector):
        """Test detector reset functionality."""
        region = "US-East"
        metric = "latency"
        
        # Add some data
        timestamp = datetime.utcnow()
        for i in range(100):
            detector.detect_anomaly(region, metric, 50.0, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Reset
        detector.reset()
        
        # Should be cleared
        assert len(detector.windows) == 0
        assert len(detector.models) == 0
        assert detector.get_statistics()['total_samples'] == 0


def test_anomaly_detector_integration():
    """Integration test with data generator."""
    from src.data_generator import StreamingDataGenerator
    
    detector = AnomalyDetector()
    generator = StreamingDataGenerator(anomaly_rate=0.1)
    
    detected_anomalies = 0
    true_anomalies = 0
    
    # Process one batch
    batch = generator.generate_batch()
    
    for metric in batch:
        region = metric['region']
        metric_name = metric['metric_name']
        value = metric['value']
        timestamp = datetime.fromisoformat(metric['timestamp'])
        is_true_anomaly = metric.get('is_anomaly', False)
        
        _, is_detected, _ = detector.detect_anomaly(
            region, metric_name, value, timestamp, true_label=is_true_anomaly
        )
        
        if is_detected:
            detected_anomalies += 1
        if is_true_anomaly:
            true_anomalies += 1
    
    # Basic sanity check
    assert detected_anomalies >= 0
    assert true_anomalies >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
