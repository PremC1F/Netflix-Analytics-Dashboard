"""
Real-time metrics processing and aggregation.

Processes streaming metrics to calculate aggregates, percentiles, health scores,
and SLA compliance in real-time.
"""

import numpy as np
import pandas as pd
from collections import deque, defaultdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsProcessor:
    """
    Real-time metrics processor for streaming data.
    
    Features:
    - Multi-window aggregations (1min, 5min, 1hour)
    - Percentile calculations (p50, p95, p99)
    - Derived metrics (error rate, availability)
    - Health scoring
    - SLA compliance tracking
    - Metric correlations
    """
    
    def __init__(self):
        """Initialize the metrics processor."""
        # Time windows in seconds
        self.windows = {
            '1min': 60,
            '5min': 300,
            '1hour': 3600
        }
        
        # Data storage for each window
        self.window_data: Dict[str, Dict[str, deque]] = {
            window: defaultdict(deque) for window in self.windows
        }
        
        # Aggregated metrics cache
        self.aggregates: Dict[str, Dict] = {}
        
        # Health scores
        self.health_scores: Dict[str, float] = {}
        
        # SLA thresholds
        self.sla_thresholds = {
            'latency': 100,      # ms
            'error_rate': 1.0,   # %
            'buffer_ratio': 95.0, # %
            'availability': 99.9  # %
        }
        
        # SLA compliance tracking
        self.sla_violations: Dict[str, int] = defaultdict(int)
        self.sla_checks: Dict[str, int] = defaultdict(int)
        
        # Correlation tracking
        self.correlation_data: Dict[str, List] = defaultdict(list)
        
        logger.info("MetricsProcessor initialized")
    
    def get_key(self, region: str, metric_name: str) -> str:
        """Generate unique key for metric-region combination."""
        return f"{region}_{metric_name}"
    
    def add_metric(
        self, 
        region: str, 
        metric_name: str, 
        value: float, 
        timestamp: datetime
    ):
        """
        Add a metric to all time windows.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Metric value
            timestamp: Timestamp
        """
        key = self.get_key(region, metric_name)
        
        data_point = {
            'value': value,
            'timestamp': timestamp
        }
        
        # Add to all windows
        for window_name in self.windows:
            self.window_data[window_name][key].append(data_point)
        
        # Clean old data from windows
        self._clean_windows(timestamp)
        
        # Store for correlation analysis
        self.correlation_data[f"{region}_all"].append({
            'metric': metric_name,
            'value': value,
            'timestamp': timestamp
        })
    
    def _clean_windows(self, current_time: datetime):
        """
        Remove expired data from time windows.
        
        Args:
            current_time: Current timestamp
        """
        for window_name, window_seconds in self.windows.items():
            cutoff_time = current_time - timedelta(seconds=window_seconds)
            
            for key in list(self.window_data[window_name].keys()):
                window = self.window_data[window_name][key]
                
                # Remove old data points
                while window and window[0]['timestamp'] < cutoff_time:
                    window.popleft()
    
    def calculate_percentile(self, values: List[float], percentile: float) -> float:
        """
        Calculate percentile of values.
        
        Args:
            values: List of values
            percentile: Percentile to calculate (0-100)
            
        Returns:
            Percentile value
        """
        if not values:
            return 0.0
        return np.percentile(values, percentile)
    
    def calculate_aggregates(
        self, 
        region: str, 
        metric_name: str, 
        window: str = '1min'
    ) -> Dict:
        """
        Calculate aggregates for a metric in a time window.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            window: Time window ('1min', '5min', '1hour')
            
        Returns:
            Dictionary of aggregates
        """
        key = self.get_key(region, metric_name)
        
        if key not in self.window_data[window]:
            return {}
        
        data = self.window_data[window][key]
        
        if not data:
            return {}
        
        values = [dp['value'] for dp in data]
        
        aggregates = {
            'count': len(values),
            'mean': round(np.mean(values), 2),
            'median': round(np.median(values), 2),
            'std': round(np.std(values), 2),
            'min': round(np.min(values), 2),
            'max': round(np.max(values), 2),
            'p50': round(self.calculate_percentile(values, 50), 2),
            'p95': round(self.calculate_percentile(values, 95), 2),
            'p99': round(self.calculate_percentile(values, 99), 2),
            'sum': round(np.sum(values), 2)
        }
        
        return aggregates
    
    def calculate_derived_metrics(
        self, 
        region: str, 
        window: str = '1min'
    ) -> Dict:
        """
        Calculate derived metrics for a region.
        
        Derived metrics:
        - Availability: 100 - error_rate
        - Error budget burn rate
        - QPS per user (simulated)
        
        Args:
            region: Geographic region
            window: Time window
            
        Returns:
            Dictionary of derived metrics
        """
        error_key = self.get_key(region, 'error_rate')
        qps_key = self.get_key(region, 'qps')
        latency_key = self.get_key(region, 'latency')
        buffer_key = self.get_key(region, 'buffer_ratio')
        
        derived = {}
        
        # Availability
        error_agg = self.calculate_aggregates(region, 'error_rate', window)
        if error_agg:
            availability = 100 - error_agg['mean']
            derived['availability'] = round(availability, 3)
        
        # Request success rate
        if error_agg:
            derived['success_rate'] = round(100 - error_agg['mean'], 2)
        
        # Total requests in window
        qps_agg = self.calculate_aggregates(region, 'qps', window)
        if qps_agg:
            window_seconds = self.windows[window]
            total_requests = qps_agg['mean'] * window_seconds
            derived['total_requests'] = int(total_requests)
        
        # Failed requests
        if error_agg and qps_agg:
            failed_requests = (error_agg['mean'] / 100) * derived.get('total_requests', 0)
            derived['failed_requests'] = int(failed_requests)
        
        # Latency budget consumption
        latency_agg = self.calculate_aggregates(region, 'latency', window)
        if latency_agg:
            latency_budget = self.sla_thresholds['latency']
            budget_used = (latency_agg['p95'] / latency_budget) * 100
            derived['latency_budget_used'] = round(budget_used, 2)
        
        # Buffer health score
        buffer_agg = self.calculate_aggregates(region, 'buffer_ratio', window)
        if buffer_agg:
            buffer_target = self.sla_thresholds['buffer_ratio']
            buffer_health = (buffer_agg['mean'] / buffer_target) * 100
            derived['buffer_health'] = round(min(100, buffer_health), 2)
        
        return derived
    
    def calculate_health_score(self, region: str, window: str = '1min') -> float:
        """
        Calculate overall health score for a region.
        
        Health score (0-100) based on:
        - Error rate (40% weight)
        - Latency (30% weight)
        - Buffer ratio (30% weight)
        
        Args:
            region: Geographic region
            window: Time window
            
        Returns:
            Health score (0-100)
        """
        weights = {
            'error_rate': 0.40,
            'latency': 0.30,
            'buffer_ratio': 0.30
        }
        
        scores = {}
        
        # Error rate score (lower is better)
        error_agg = self.calculate_aggregates(region, 'error_rate', window)
        if error_agg:
            error_score = max(0, 100 - (error_agg['mean'] / self.sla_thresholds['error_rate']) * 100)
            scores['error_rate'] = error_score
        
        # Latency score (lower is better)
        latency_agg = self.calculate_aggregates(region, 'latency', window)
        if latency_agg:
            latency_score = max(0, 100 - (latency_agg['p95'] / self.sla_thresholds['latency']) * 100)
            scores['latency'] = latency_score
        
        # Buffer ratio score (higher is better)
        buffer_agg = self.calculate_aggregates(region, 'buffer_ratio', window)
        if buffer_agg:
            buffer_score = (buffer_agg['mean'] / 100) * 100
            scores['buffer_ratio'] = buffer_score
        
        # Calculate weighted average
        if not scores:
            return 0.0
        
        total_score = sum(scores[k] * weights[k] for k in scores if k in weights)
        total_weight = sum(weights[k] for k in scores if k in weights)
        
        health_score = total_score / total_weight if total_weight > 0 else 0.0
        
        key = f"{region}_{window}"
        self.health_scores[key] = round(health_score, 2)
        
        return round(health_score, 2)
    
    def check_sla_compliance(self, region: str, window: str = '1min') -> Dict:
        """
        Check SLA compliance for a region.
        
        Args:
            region: Geographic region
            window: Time window
            
        Returns:
            Dictionary of SLA compliance status
        """
        compliance = {}
        
        # Check latency SLA
        latency_agg = self.calculate_aggregates(region, 'latency', window)
        if latency_agg:
            latency_key = f"{region}_latency_{window}"
            self.sla_checks[latency_key] += 1
            
            is_compliant = latency_agg['p95'] <= self.sla_thresholds['latency']
            compliance['latency'] = {
                'compliant': is_compliant,
                'value': latency_agg['p95'],
                'threshold': self.sla_thresholds['latency']
            }
            
            if not is_compliant:
                self.sla_violations[latency_key] += 1
        
        # Check error rate SLA
        error_agg = self.calculate_aggregates(region, 'error_rate', window)
        if error_agg:
            error_key = f"{region}_error_rate_{window}"
            self.sla_checks[error_key] += 1
            
            is_compliant = error_agg['mean'] <= self.sla_thresholds['error_rate']
            compliance['error_rate'] = {
                'compliant': is_compliant,
                'value': error_agg['mean'],
                'threshold': self.sla_thresholds['error_rate']
            }
            
            if not is_compliant:
                self.sla_violations[error_key] += 1
        
        # Check buffer ratio SLA
        buffer_agg = self.calculate_aggregates(region, 'buffer_ratio', window)
        if buffer_agg:
            buffer_key = f"{region}_buffer_ratio_{window}"
            self.sla_checks[buffer_key] += 1
            
            is_compliant = buffer_agg['mean'] >= self.sla_thresholds['buffer_ratio']
            compliance['buffer_ratio'] = {
                'compliant': is_compliant,
                'value': buffer_agg['mean'],
                'threshold': self.sla_thresholds['buffer_ratio']
            }
            
            if not is_compliant:
                self.sla_violations[buffer_key] += 1
        
        # Calculate overall compliance rate
        if self.sla_checks:
            total_checks = sum(self.sla_checks.values())
            total_violations = sum(self.sla_violations.values())
            compliance_rate = ((total_checks - total_violations) / total_checks) * 100
            compliance['overall_rate'] = round(compliance_rate, 2)
        
        return compliance
    
    def calculate_correlations(self, region: str, window: str = '5min') -> Dict:
        """
        Calculate correlations between metrics.
        
        Args:
            region: Geographic region
            window: Time window
            
        Returns:
            Dictionary of correlation coefficients
        """
        metrics = ['qps', 'latency', 'error_rate', 'buffer_ratio']
        
        # Collect data for each metric
        metric_data = {}
        for metric in metrics:
            agg_key = self.get_key(region, metric)
            if agg_key in self.window_data[window]:
                values = [dp['value'] for dp in self.window_data[window][agg_key]]
                if values:
                    metric_data[metric] = values
        
        # Calculate pairwise correlations
        correlations = {}
        for i, metric1 in enumerate(metrics):
            for metric2 in metrics[i+1:]:
                if metric1 in metric_data and metric2 in metric_data:
                    # Align lengths
                    min_len = min(len(metric_data[metric1]), len(metric_data[metric2]))
                    data1 = metric_data[metric1][-min_len:]
                    data2 = metric_data[metric2][-min_len:]
                    
                    if len(data1) > 1:
                        corr = np.corrcoef(data1, data2)[0, 1]
                        correlations[f"{metric1}_vs_{metric2}"] = round(corr, 3)
        
        return correlations
    
    def get_statistics(self) -> Dict:
        """
        Get processor statistics.
        
        Returns:
            Dictionary of statistics
        """
        total_metrics = sum(
            len(self.window_data['1min'][key]) 
            for key in self.window_data['1min']
        )
        
        total_sla_checks = sum(self.sla_checks.values())
        total_violations = sum(self.sla_violations.values())
        
        compliance_rate = (
            ((total_sla_checks - total_violations) / total_sla_checks * 100)
            if total_sla_checks > 0 else 100.0
        )
        
        return {
            "metrics_tracked": len(self.window_data['1min']),
            "total_data_points": total_metrics,
            "sla_checks": total_sla_checks,
            "sla_violations": total_violations,
            "sla_compliance_rate": round(compliance_rate, 2),
            "health_scores": self.health_scores
        }


def main():
    """Test the metrics processor."""
    from data_generator import StreamingDataGenerator
    
    print("Testing Metrics Processor")
    print("=" * 50)
    
    processor = MetricsProcessor()
    generator = StreamingDataGenerator()
    
    sample_count = 0
    
    def process_batch(batch):
        nonlocal sample_count
        
        for metric in batch:
            region = metric['region']
            metric_name = metric['metric_name']
            value = metric['value']
            timestamp = datetime.fromisoformat(metric['timestamp'])
            
            processor.add_metric(region, metric_name, value, timestamp)
            sample_count += 1
            
            # Print stats every 200 samples
            if sample_count % 200 == 0:
                health = processor.calculate_health_score(region, '1min')
                sla = processor.check_sla_compliance(region, '1min')
                
                print(f"\n📊 {region} Health: {health:.1f}/100")
                print(f"   SLA Compliance: {sla.get('overall_rate', 0):.1f}%")
    
    print("\nProcessing metrics for 20 seconds...\n")
    generator.stream(duration_seconds=20, callback=process_batch)
    
    print("\n" + "=" * 50)
    print("Statistics:")
    stats = processor.get_statistics()
    print(f"  Metrics Tracked: {stats['metrics_tracked']}")
    print(f"  Data Points: {stats['total_data_points']:,}")
    print(f"  SLA Compliance: {stats['sla_compliance_rate']:.2f}%")


if __name__ == "__main__":
    main()
