"""
Real-time streaming data generator for Netflix metrics simulation.

Generates realistic streaming metrics with seasonal patterns, regional variations,
and injected anomalies to simulate production Netflix traffic.
"""

import json
import time
import random
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StreamingDataGenerator:
    """
    Generates realistic Netflix streaming metrics with patterns and anomalies.
    
    Simulates:
    - QPS (Queries Per Second)
    - Latency (ms)
    - Error Rate (%)
    - Buffer Ratio (%)
    - Multiple regions with different baselines
    - Daily seasonal patterns (peak at 8-11pm)
    - Random anomalies (5% of time)
    """
    
    def __init__(self, anomaly_rate: float = 0.05):
        """
        Initialize the data generator.
        
        Args:
            anomaly_rate: Probability of injecting anomalies (default 5%)
        """
        self.anomaly_rate = anomaly_rate
        self.regions = ["US-East", "US-West", "EU", "APAC"]
        self.metric_types = ["qps", "latency", "error_rate", "buffer_ratio"]
        
        # Baseline values for each metric by region
        self.baselines = {
            "US-East": {"qps": 150000, "latency": 45, "error_rate": 0.1, "buffer_ratio": 98.5},
            "US-West": {"qps": 120000, "latency": 50, "error_rate": 0.12, "buffer_ratio": 98.2},
            "EU": {"qps": 180000, "latency": 55, "error_rate": 0.08, "buffer_ratio": 98.8},
            "APAC": {"qps": 100000, "latency": 65, "error_rate": 0.15, "buffer_ratio": 97.9}
        }
        
        # Metric-specific noise parameters
        self.noise_factors = {
            "qps": 0.05,           # 5% noise
            "latency": 0.10,       # 10% noise
            "error_rate": 0.20,    # 20% noise
            "buffer_ratio": 0.01   # 1% noise
        }
        
        # Anomaly injection state
        self.anomaly_active = False
        self.anomaly_start_time = None
        self.anomaly_duration = 0
        self.anomaly_metrics = []
        
        logger.info(f"StreamingDataGenerator initialized with {len(self.regions)} regions")
    
    def get_time_of_day_multiplier(self, timestamp: datetime) -> float:
        """
        Calculate seasonal multiplier based on time of day.
        
        Peak hours: 8pm-11pm (2.0x traffic)
        Low hours: 3am-6am (0.4x traffic)
        
        Args:
            timestamp: Current timestamp
            
        Returns:
            Multiplier for baseline metrics
        """
        hour = timestamp.hour
        
        # Peak evening hours (8pm-11pm)
        if 20 <= hour <= 23:
            return 1.8 + 0.2 * np.sin((hour - 20) * np.pi / 3)
        
        # High usage afternoon/evening (6pm-8pm)
        elif 18 <= hour < 20:
            return 1.4 + 0.4 * (hour - 18) / 2
        
        # Business hours (9am-6pm)
        elif 9 <= hour < 18:
            return 1.0 + 0.2 * np.sin((hour - 9) * np.pi / 9)
        
        # Early morning low (3am-6am)
        elif 3 <= hour < 6:
            return 0.4 + 0.1 * (hour - 3) / 3
        
        # Late night decline (11pm-3am)
        elif hour >= 23 or hour < 3:
            if hour >= 23:
                hour_normalized = hour - 23
            else:
                hour_normalized = hour + 1
            return 1.8 - 1.4 * (hour_normalized / 4)
        
        # Morning ramp up (6am-9am)
        else:
            return 0.5 + 0.5 * (hour - 6) / 3
    
    def inject_anomaly_check(self) -> bool:
        """
        Determine if an anomaly should be active.
        
        Anomalies last between 30-300 seconds once triggered.
        
        Returns:
            True if anomaly should be active
        """
        current_time = time.time()
        
        # Check if existing anomaly should end
        if self.anomaly_active:
            if current_time - self.anomaly_start_time >= self.anomaly_duration:
                self.anomaly_active = False
                logger.warning(f"Anomaly ended. Duration: {self.anomaly_duration}s")
                return False
            return True
        
        # Check if new anomaly should start
        if random.random() < self.anomaly_rate / 10:  # Adjust for 100ms intervals
            self.anomaly_active = True
            self.anomaly_start_time = current_time
            self.anomaly_duration = random.uniform(30, 300)
            
            # Randomly select metrics to affect
            self.anomaly_metrics = random.sample(
                self.metric_types, 
                k=random.randint(1, len(self.metric_types))
            )
            
            logger.warning(
                f"Anomaly started! Duration: {self.anomaly_duration:.1f}s, "
                f"Affected metrics: {self.anomaly_metrics}"
            )
            return True
        
        return False
    
    def apply_anomaly(self, metric_name: str, base_value: float) -> float:
        """
        Apply anomaly transformation to a metric value.
        
        Args:
            metric_name: Name of the metric
            base_value: Base value before anomaly
            
        Returns:
            Anomalous value
        """
        if metric_name not in self.anomaly_metrics:
            return base_value
        
        anomaly_type = random.choice(['spike', 'drop', 'oscillate'])
        
        if anomaly_type == 'spike':
            # Spike anomaly (2-5x increase)
            if metric_name in ['qps']:
                return base_value * random.uniform(2.0, 5.0)
            elif metric_name in ['latency', 'error_rate']:
                return base_value * random.uniform(3.0, 10.0)
            else:  # buffer_ratio
                return max(0, base_value - random.uniform(10, 30))
        
        elif anomaly_type == 'drop':
            # Drop anomaly (50-80% decrease)
            if metric_name in ['qps']:
                return base_value * random.uniform(0.2, 0.5)
            elif metric_name in ['latency']:
                return base_value * random.uniform(0.5, 0.8)
            elif metric_name in ['error_rate']:
                return base_value * random.uniform(0.3, 0.7)
            else:  # buffer_ratio
                return base_value * random.uniform(0.85, 0.95)
        
        else:  # oscillate
            # Oscillating anomaly
            oscillation = np.sin(time.time() * 2) * 0.3
            return base_value * (1 + oscillation)
    
    def generate_metric(
        self, 
        region: str, 
        metric_name: str, 
        timestamp: datetime
    ) -> Tuple[float, bool]:
        """
        Generate a single metric value with seasonality and potential anomalies.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            timestamp: Current timestamp
            
        Returns:
            Tuple of (metric_value, is_anomaly)
        """
        # Get baseline and seasonal adjustment
        baseline = self.baselines[region][metric_name]
        seasonal_multiplier = self.get_time_of_day_multiplier(timestamp)
        
        # Apply seasonal pattern (affects QPS most, others less)
        if metric_name == "qps":
            adjusted_baseline = baseline * seasonal_multiplier
        elif metric_name in ["latency", "error_rate"]:
            # Latency/errors increase slightly during peak hours
            adjusted_baseline = baseline * (1 + (seasonal_multiplier - 1) * 0.3)
        else:  # buffer_ratio
            # Buffer ratio decreases slightly during peak hours
            adjusted_baseline = baseline * (1 - (seasonal_multiplier - 1) * 0.05)
        
        # Add random noise
        noise_factor = self.noise_factors[metric_name]
        noise = np.random.normal(0, noise_factor * adjusted_baseline)
        value = adjusted_baseline + noise
        
        # Check for anomalies
        is_anomaly = self.inject_anomaly_check()
        if is_anomaly:
            value = self.apply_anomaly(metric_name, value)
        
        # Ensure valid ranges
        if metric_name == "error_rate":
            value = max(0, min(100, value))
        elif metric_name == "buffer_ratio":
            value = max(0, min(100, value))
        elif metric_name in ["qps", "latency"]:
            value = max(0, value)
        
        return round(value, 2), is_anomaly
    
    def generate_batch(self) -> List[Dict]:
        """
        Generate a batch of metrics for all regions and metric types.
        
        Returns:
            List of metric dictionaries
        """
        timestamp = datetime.utcnow()
        batch = []
        
        for region in self.regions:
            for metric_name in self.metric_types:
                value, is_anomaly = self.generate_metric(region, metric_name, timestamp)
                
                metric_data = {
                    "timestamp": timestamp.isoformat(),
                    "region": region,
                    "metric_name": metric_name,
                    "value": value,
                    "is_anomaly": is_anomaly
                }
                batch.append(metric_data)
        
        return batch
    
    def stream(self, duration_seconds: int = None, callback=None):
        """
        Stream metrics continuously.
        
        Args:
            duration_seconds: How long to stream (None for infinite)
            callback: Function to call with each batch
        """
        start_time = time.time()
        batch_count = 0
        
        logger.info("Starting metric stream...")
        
        try:
            while True:
                # Check duration limit
                if duration_seconds and (time.time() - start_time) > duration_seconds:
                    break
                
                # Generate and emit batch
                batch = self.generate_batch()
                batch_count += 1
                
                if callback:
                    callback(batch)
                else:
                    # Default: print JSON
                    for metric in batch:
                        print(json.dumps(metric))
                
                # Stream at 100ms intervals
                time.sleep(0.1)
                
                # Log stats every 100 batches (10 seconds)
                if batch_count % 100 == 0:
                    logger.info(
                        f"Streamed {batch_count} batches "
                        f"({batch_count * len(batch)} metrics)"
                    )
        
        except KeyboardInterrupt:
            logger.info(f"\nStream stopped. Generated {batch_count} batches.")
    
    def get_statistics(self) -> Dict:
        """
        Get generator statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "regions": len(self.regions),
            "metric_types": len(self.metric_types),
            "metrics_per_batch": len(self.regions) * len(self.metric_types),
            "batches_per_second": 10,
            "metrics_per_second": len(self.regions) * len(self.metric_types) * 10,
            "anomaly_rate": self.anomaly_rate
        }


def main():
    """Main entry point for testing the generator."""
    print("Netflix Streaming Metrics Generator")
    print("=" * 50)
    
    generator = StreamingDataGenerator(anomaly_rate=0.05)
    stats = generator.get_statistics()
    
    print(f"\nConfiguration:")
    print(f"  Regions: {stats['regions']}")
    print(f"  Metric Types: {stats['metric_types']}")
    print(f"  Metrics/Second: {stats['metrics_per_second']}")
    print(f"  Anomaly Rate: {stats['anomaly_rate']*100}%")
    print(f"\nStreaming metrics (Ctrl+C to stop)...\n")
    
    generator.stream(duration_seconds=30)  # Stream for 30 seconds as demo


if __name__ == "__main__":
    main()
