"""
Tests for metrics processor.

Verifies:
- Aggregation calculations
- Rolling window management
- Derived metrics
- Concurrent processing
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
import sys
import os
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.metrics_processor import MetricsProcessor


class TestMetricsProcessor:
    """Test suite for MetricsProcessor."""
    
    @pytest.fixture
    def processor(self):
        """Create a fresh processor for each test."""
        return MetricsProcessor()
    
    def test_initialization(self, processor):
        """Test processor initialization."""
        assert '1min' in processor.windows
        assert '5min' in processor.windows
        assert '1hour' in processor.windows
        assert processor.windows['1min'] == 60
        assert processor.windows['5min'] == 300
        assert processor.windows['1hour'] == 3600
    
    def test_add_metric(self, processor):
        """Test adding metrics."""
        region = "US-East"
        metric = "qps"
        value = 100000
        timestamp = datetime.utcnow()
        
        processor.add_metric(region, metric, value, timestamp)
        
        key = processor.get_key(region, metric)
        assert len(processor.window_data['1min'][key]) == 1
    
    def test_window_cleanup(self, processor):
        """Test that old data is removed from windows."""
        region = "US-East"
        metric = "qps"
        
        # Add old data
        old_timestamp = datetime.utcnow() - timedelta(seconds=120)
        processor.add_metric(region, metric, 100000, old_timestamp)
        
        # Add new data
        new_timestamp = datetime.utcnow()
        processor.add_metric(region, metric, 110000, new_timestamp)
        
        # Trigger cleanup
        processor._clean_windows(new_timestamp)
        
        key = processor.get_key(region, metric)
        # 1min window should only have recent data
        for dp in processor.window_data['1min'][key]:
            assert dp['timestamp'] >= new_timestamp - timedelta(seconds=60)
    
    def test_calculate_percentile(self, processor):
        """Test percentile calculation."""
        values = list(range(101))  # 0 to 100
        
        p50 = processor.calculate_percentile(values, 50)
        p95 = processor.calculate_percentile(values, 95)
        p99 = processor.calculate_percentile(values, 99)
        
        assert 49 <= p50 <= 51
        assert 94 <= p95 <= 96
        assert 98 <= p99 <= 100
    
    def test_calculate_aggregates(self, processor):
        """Test aggregate calculations."""
        region = "US-East"
        metric = "qps"
        
        # Add test data
        timestamp = datetime.utcnow()
        values = [100000 + i * 1000 for i in range(50)]
        
        for value in values:
            processor.add_metric(region, metric, value, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Calculate aggregates
        agg = processor.calculate_aggregates(region, metric, '1min')
        
        assert agg['count'] == 50
        assert 'mean' in agg
        assert 'median' in agg
        assert 'std' in agg
        assert 'min' in agg
        assert 'max' in agg
        assert 'p50' in agg
        assert 'p95' in agg
        assert 'p99' in agg
        assert agg['min'] == 100000
        assert agg['max'] == 149000
    
    def test_calculate_aggregates_empty(self, processor):
        """Test aggregates with no data."""
        region = "US-East"
        metric = "qps"
        
        agg = processor.calculate_aggregates(region, metric, '1min')
        assert agg == {}
    
    def test_derived_metrics(self, processor):
        """Test derived metrics calculation."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add data for all metrics
        for i in range(50):
            processor.add_metric(region, 'qps', 100000, timestamp)
            processor.add_metric(region, 'latency', 50, timestamp)
            processor.add_metric(region, 'error_rate', 0.5, timestamp)
            processor.add_metric(region, 'buffer_ratio', 98, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Calculate derived metrics
        derived = processor.calculate_derived_metrics(region, '1min')
        
        assert 'availability' in derived
        assert 'success_rate' in derived
        assert 'total_requests' in derived
        assert derived['availability'] > 99  # Should be 99.5%
    
    def test_health_score(self, processor):
        """Test health score calculation."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add good metrics
        for i in range(50):
            processor.add_metric(region, 'qps', 100000, timestamp)
            processor.add_metric(region, 'latency', 50, timestamp)
            processor.add_metric(region, 'error_rate', 0.1, timestamp)
            processor.add_metric(region, 'buffer_ratio', 99, timestamp)
            timestamp += timedelta(seconds=1)
        
        health = processor.calculate_health_score(region, '1min')
        
        assert 0 <= health <= 100
        assert health > 90  # Should be high with good metrics
    
    def test_health_score_poor_metrics(self, processor):
        """Test health score with poor metrics."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add poor metrics
        for i in range(50):
            processor.add_metric(region, 'latency', 200, timestamp)  # High latency
            processor.add_metric(region, 'error_rate', 5.0, timestamp)  # High errors
            processor.add_metric(region, 'buffer_ratio', 85, timestamp)  # Low buffer
            timestamp += timedelta(seconds=1)
        
        health = processor.calculate_health_score(region, '1min')
        
        assert 0 <= health <= 100
        assert health < 70  # Should be low with poor metrics
    
    def test_sla_compliance(self, processor):
        """Test SLA compliance checking."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add metrics meeting SLA
        for i in range(50):
            processor.add_metric(region, 'latency', 80, timestamp)
            processor.add_metric(region, 'error_rate', 0.5, timestamp)
            processor.add_metric(region, 'buffer_ratio', 98, timestamp)
            timestamp += timedelta(seconds=1)
        
        sla = processor.check_sla_compliance(region, '1min')
        
        assert 'latency' in sla
        assert 'error_rate' in sla
        assert 'buffer_ratio' in sla
        assert sla['latency']['compliant'] == True
        assert sla['error_rate']['compliant'] == True
        assert sla['buffer_ratio']['compliant'] == True
    
    def test_sla_violation(self, processor):
        """Test SLA violation detection."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add metrics violating SLA
        for i in range(50):
            processor.add_metric(region, 'latency', 150, timestamp)  # Above threshold
            processor.add_metric(region, 'error_rate', 2.0, timestamp)  # Above threshold
            timestamp += timedelta(seconds=1)
        
        sla = processor.check_sla_compliance(region, '1min')
        
        assert sla['latency']['compliant'] == False
        assert sla['error_rate']['compliant'] == False
    
    def test_correlations(self, processor):
        """Test metric correlation calculation."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        # Add correlated data (latency increases with QPS)
        for i in range(100):
            qps = 100000 + i * 1000
            latency = 50 + i * 0.5  # Correlated with QPS
            
            processor.add_metric(region, 'qps', qps, timestamp)
            processor.add_metric(region, 'latency', latency, timestamp)
            timestamp += timedelta(seconds=1)
        
        correlations = processor.calculate_correlations(region, '5min')
        
        if 'qps_vs_latency' in correlations:
            # Should show positive correlation
            assert correlations['qps_vs_latency'] > 0.5
    
    def test_multiple_windows(self, processor):
        """Test data in multiple time windows."""
        region = "US-East"
        metric = "qps"
        
        timestamp = datetime.utcnow()
        
        # Add data
        for i in range(200):
            processor.add_metric(region, metric, 100000, timestamp)
            timestamp += timedelta(seconds=1)
        
        # Check each window has data
        key = processor.get_key(region, metric)
        assert len(processor.window_data['1min'][key]) > 0
        assert len(processor.window_data['5min'][key]) > 0
        assert len(processor.window_data['1hour'][key]) > 0
    
    def test_statistics(self, processor):
        """Test statistics generation."""
        region = "US-East"
        timestamp = datetime.utcnow()
        
        for i in range(50):
            processor.add_metric(region, 'qps', 100000, timestamp)
            processor.add_metric(region, 'latency', 50, timestamp)
            timestamp += timedelta(seconds=1)
        
        stats = processor.get_statistics()
        
        assert 'metrics_tracked' in stats
        assert 'total_data_points' in stats
        assert 'sla_compliance_rate' in stats
        assert stats['metrics_tracked'] > 0
    
    def test_concurrent_processing(self, processor):
        """Test concurrent metric processing."""
        regions = ["US-East", "US-West", "EU", "APAC"]
        metrics = ["qps", "latency", "error_rate", "buffer_ratio"]
        
        def add_metrics(region):
            timestamp = datetime.utcnow()
            for i in range(100):
                for metric in metrics:
                    value = 100000 if metric == 'qps' else 50
                    processor.add_metric(region, metric, value, timestamp)
                timestamp += timedelta(seconds=1)
        
        # Process concurrently
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(add_metrics, region) for region in regions]
            for future in futures:
                future.result()
        
        # All regions should have data
        stats = processor.get_statistics()
        assert stats['metrics_tracked'] >= len(regions) * len(metrics)
    
    def test_edge_case_zero_values(self, processor):
        """Test handling of zero values."""
        region = "US-East"
        metric = "error_rate"
        timestamp = datetime.utcnow()
        
        # Add zeros
        for i in range(50):
            processor.add_metric(region, metric, 0.0, timestamp)
            timestamp += timedelta(seconds=1)
        
        agg = processor.calculate_aggregates(region, metric, '1min')
        
        assert agg['mean'] == 0.0
        assert agg['std'] == 0.0
    
    def test_percentile_edge_cases(self, processor):
        """Test percentile with edge cases."""
        # Empty list
        assert processor.calculate_percentile([], 50) == 0.0
        
        # Single value
        assert processor.calculate_percentile([100], 50) == 100
        
        # Two values
        result = processor.calculate_percentile([10, 20], 50)
        assert 10 <= result <= 20


def test_processor_integration():
    """Integration test with data generator."""
    from src.data_generator import StreamingDataGenerator
    
    processor = MetricsProcessor()
    generator = StreamingDataGenerator()
    
    # Process batches
    for _ in range(10):
        batch = generator.generate_batch()
        for metric in batch:
            region = metric['region']
            metric_name = metric['metric_name']
            value = metric['value']
            timestamp = datetime.fromisoformat(metric['timestamp'])
            
            processor.add_metric(region, metric_name, value, timestamp)
    
    # Should have data
    stats = processor.get_statistics()
    assert stats['total_data_points'] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
