"""
Intelligent alert system for streaming metrics.

Provides threshold-based and ML-based alerting with prioritization,
deduplication, and alert fatigue tracking.
"""

import hashlib
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertPriority(Enum):
    """Alert priority levels."""
    P0 = "P0"  # Critical - Immediate action required
    P1 = "P1"  # High - Action required within hours
    P2 = "P2"  # Medium - Action required within day


class AlertType(Enum):
    """Types of alerts."""
    THRESHOLD = "threshold"
    ANOMALY = "anomaly"
    SLA_VIOLATION = "sla_violation"
    FORECAST = "forecast"


class Alert:
    """Represents a single alert."""
    
    def __init__(
        self,
        alert_type: AlertType,
        priority: AlertPriority,
        region: str,
        metric_name: str,
        message: str,
        value: float,
        threshold: Optional[float] = None,
        metadata: Optional[Dict] = None
    ):
        self.alert_id = self._generate_id(region, metric_name, alert_type, message)
        self.alert_type = alert_type
        self.priority = priority
        self.region = region
        self.metric_name = metric_name
        self.message = message
        self.value = value
        self.threshold = threshold
        self.metadata = metadata or {}
        self.timestamp = datetime.utcnow()
        self.acknowledged = False
        self.resolved = False
        self.resolution_time = None
    
    def _generate_id(self, region: str, metric: str, alert_type: AlertType, message: str) -> str:
        """Generate unique alert ID for deduplication."""
        content = f"{region}_{metric}_{alert_type.value}_{message}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict:
        """Convert alert to dictionary."""
        return {
            'alert_id': self.alert_id,
            'alert_type': self.alert_type.value,
            'priority': self.priority.value,
            'region': self.region,
            'metric_name': self.metric_name,
            'message': self.message,
            'value': self.value,
            'threshold': self.threshold,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat(),
            'acknowledged': self.acknowledged,
            'resolved': self.resolved,
            'resolution_time': self.resolution_time.isoformat() if self.resolution_time else None
        }
    
    def acknowledge(self):
        """Acknowledge the alert."""
        self.acknowledged = True
        logger.info(f"Alert {self.alert_id} acknowledged")
    
    def resolve(self):
        """Mark alert as resolved."""
        self.resolved = True
        self.resolution_time = datetime.utcnow()
        duration = (self.resolution_time - self.timestamp).total_seconds()
        logger.info(f"Alert {self.alert_id} resolved after {duration:.0f}s")


class AlertSystem:
    """
    Intelligent alert system with prioritization and deduplication.
    
    Features:
    - Threshold-based alerts
    - ML anomaly alerts
    - Alert prioritization
    - Smart deduplication
    - Alert fatigue tracking
    - Integration stubs for Slack/Email
    """
    
    def __init__(
        self,
        dedup_window_seconds: int = 300,
        max_alerts_per_hour: int = 100
    ):
        """
        Initialize the alert system.
        
        Args:
            dedup_window_seconds: Deduplication window (default 5 minutes)
            max_alerts_per_hour: Rate limit for alerts per hour
        """
        self.dedup_window_seconds = dedup_window_seconds
        self.max_alerts_per_hour = max_alerts_per_hour
        
        # Active alerts
        self.active_alerts: Dict[str, Alert] = {}
        
        # Alert history (last 24 hours)
        self.alert_history: deque = deque(maxlen=10000)
        
        # Deduplication tracking
        self.recent_alert_ids: Dict[str, datetime] = {}
        
        # Rate limiting
        self.alerts_last_hour: deque = deque(maxlen=max_alerts_per_hour)
        
        # Alert fatigue metrics
        self.fatigue_metrics = {
            'total_alerts': 0,
            'suppressed_alerts': 0,
            'acknowledged_alerts': 0,
            'resolved_alerts': 0,
            'false_positives': 0
        }
        
        # Configurable thresholds
        self.thresholds = {
            'qps': {'min': 50000, 'max': 250000},
            'latency': {'warn': 100, 'critical': 200},
            'error_rate': {'warn': 1.0, 'critical': 5.0},
            'buffer_ratio': {'warn': 95.0, 'critical': 90.0}
        }
        
        logger.info("AlertSystem initialized")
    
    def should_suppress_alert(self, alert_id: str) -> bool:
        """
        Check if alert should be suppressed due to deduplication or rate limiting.
        
        Args:
            alert_id: Alert ID
            
        Returns:
            True if alert should be suppressed
        """
        current_time = datetime.utcnow()
        
        # Check deduplication
        if alert_id in self.recent_alert_ids:
            last_alert_time = self.recent_alert_ids[alert_id]
            time_diff = (current_time - last_alert_time).total_seconds()
            
            if time_diff < self.dedup_window_seconds:
                self.fatigue_metrics['suppressed_alerts'] += 1
                return True
        
        # Check rate limiting
        cutoff_time = current_time - timedelta(hours=1)
        self.alerts_last_hour = deque(
            [t for t in self.alerts_last_hour if t > cutoff_time],
            maxlen=self.max_alerts_per_hour
        )
        
        if len(self.alerts_last_hour) >= self.max_alerts_per_hour:
            self.fatigue_metrics['suppressed_alerts'] += 1
            logger.warning(f"Alert rate limit reached: {self.max_alerts_per_hour}/hour")
            return True
        
        return False
    
    def create_threshold_alert(
        self,
        region: str,
        metric_name: str,
        value: float,
        threshold: float,
        is_above: bool = True
    ) -> Optional[Alert]:
        """
        Create threshold-based alert.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Current value
            threshold: Threshold value
            is_above: True if alert when above threshold
            
        Returns:
            Alert object or None if suppressed
        """
        # Determine priority based on severity
        if metric_name == 'error_rate':
            if value >= self.thresholds['error_rate']['critical']:
                priority = AlertPriority.P0
            elif value >= self.thresholds['error_rate']['warn']:
                priority = AlertPriority.P1
            else:
                priority = AlertPriority.P2
        elif metric_name == 'latency':
            if value >= self.thresholds['latency']['critical']:
                priority = AlertPriority.P0
            elif value >= self.thresholds['latency']['warn']:
                priority = AlertPriority.P1
            else:
                priority = AlertPriority.P2
        else:
            priority = AlertPriority.P2
        
        # Create message
        condition = "above" if is_above else "below"
        message = f"{metric_name} is {condition} threshold in {region}"
        
        alert = Alert(
            alert_type=AlertType.THRESHOLD,
            priority=priority,
            region=region,
            metric_name=metric_name,
            message=message,
            value=value,
            threshold=threshold,
            metadata={'condition': condition}
        )
        
        # Check if should suppress
        if self.should_suppress_alert(alert.alert_id):
            return None
        
        return self._add_alert(alert)
    
    def create_anomaly_alert(
        self,
        region: str,
        metric_name: str,
        value: float,
        anomaly_score: float,
        metadata: Dict
    ) -> Optional[Alert]:
        """
        Create ML-based anomaly alert.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Current value
            anomaly_score: Anomaly score from detector
            metadata: Additional metadata
            
        Returns:
            Alert object or None if suppressed
        """
        # Determine priority based on anomaly score
        if anomaly_score > 0.8:
            priority = AlertPriority.P0
        elif anomaly_score > 0.6:
            priority = AlertPriority.P1
        else:
            priority = AlertPriority.P2
        
        message = f"Anomaly detected in {metric_name} for {region}"
        
        alert = Alert(
            alert_type=AlertType.ANOMALY,
            priority=priority,
            region=region,
            metric_name=metric_name,
            message=message,
            value=value,
            metadata={**metadata, 'anomaly_score': anomaly_score}
        )
        
        if self.should_suppress_alert(alert.alert_id):
            return None
        
        return self._add_alert(alert)
    
    def create_sla_violation_alert(
        self,
        region: str,
        metric_name: str,
        value: float,
        sla_threshold: float
    ) -> Optional[Alert]:
        """
        Create SLA violation alert.
        
        Args:
            region: Geographic region
            metric_name: Type of metric
            value: Current value
            sla_threshold: SLA threshold
            
        Returns:
            Alert object or None if suppressed
        """
        priority = AlertPriority.P0  # SLA violations are always critical
        
        message = f"SLA violation: {metric_name} in {region}"
        
        alert = Alert(
            alert_type=AlertType.SLA_VIOLATION,
            priority=priority,
            region=region,
            metric_name=metric_name,
            message=message,
            value=value,
            threshold=sla_threshold,
            metadata={'violation_type': 'sla'}
        )
        
        if self.should_suppress_alert(alert.alert_id):
            return None
        
        return self._add_alert(alert)
    
    def _add_alert(self, alert: Alert) -> Alert:
        """
        Add alert to tracking systems.
        
        Args:
            alert: Alert object
            
        Returns:
            Alert object
        """
        # Add to active alerts
        self.active_alerts[alert.alert_id] = alert
        
        # Add to history
        self.alert_history.append(alert)
        
        # Update deduplication tracking
        self.recent_alert_ids[alert.alert_id] = alert.timestamp
        
        # Update rate limiting
        self.alerts_last_hour.append(alert.timestamp)
        
        # Update metrics
        self.fatigue_metrics['total_alerts'] += 1
        
        # Log alert
        logger.warning(
            f"🚨 {alert.priority.value} Alert: {alert.message} "
            f"(value={alert.value:.2f})"
        )
        
        # Send notifications (stubs)
        self._send_notification(alert)
        
        return alert
    
    def _send_notification(self, alert: Alert):
        """
        Send alert notifications to external systems.
        
        This is a stub - implement actual integrations as needed.
        
        Args:
            alert: Alert object
        """
        # Slack integration stub
        if alert.priority in [AlertPriority.P0, AlertPriority.P1]:
            self._send_slack_notification(alert)
        
        # Email integration stub
        if alert.priority == AlertPriority.P0:
            self._send_email_notification(alert)
        
        # PagerDuty integration stub
        if alert.priority == AlertPriority.P0:
            self._send_pagerduty_notification(alert)
    
    def _send_slack_notification(self, alert: Alert):
        """Slack notification stub."""
        logger.info(f"📱 Slack notification sent for alert {alert.alert_id}")
        # Implement: requests.post(SLACK_WEBHOOK_URL, json=alert.to_dict())
    
    def _send_email_notification(self, alert: Alert):
        """Email notification stub."""
        logger.info(f"📧 Email notification sent for alert {alert.alert_id}")
        # Implement: send_email(to=ONCALL_EMAIL, subject=alert.message, ...)
    
    def _send_pagerduty_notification(self, alert: Alert):
        """PagerDuty notification stub."""
        logger.info(f"📟 PagerDuty notification sent for alert {alert.alert_id}")
        # Implement: PagerDuty API integration
    
    def acknowledge_alert(self, alert_id: str):
        """Acknowledge an alert."""
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id].acknowledge()
            self.fatigue_metrics['acknowledged_alerts'] += 1
    
    def resolve_alert(self, alert_id: str):
        """Resolve an alert."""
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id].resolve()
            self.fatigue_metrics['resolved_alerts'] += 1
            # Remove from active alerts
            del self.active_alerts[alert_id]
    
    def mark_false_positive(self, alert_id: str):
        """Mark alert as false positive."""
        if alert_id in self.active_alerts:
            self.resolve_alert(alert_id)
            self.fatigue_metrics['false_positives'] += 1
    
    def get_active_alerts(
        self,
        priority: Optional[AlertPriority] = None,
        region: Optional[str] = None
    ) -> List[Alert]:
        """
        Get active alerts with optional filtering.
        
        Args:
            priority: Filter by priority
            region: Filter by region
            
        Returns:
            List of alerts
        """
        alerts = list(self.active_alerts.values())
        
        if priority:
            alerts = [a for a in alerts if a.priority == priority]
        
        if region:
            alerts = [a for a in alerts if a.region == region]
        
        # Sort by priority and timestamp
        priority_order = {AlertPriority.P0: 0, AlertPriority.P1: 1, AlertPriority.P2: 2}
        alerts.sort(key=lambda a: (priority_order[a.priority], a.timestamp), reverse=True)
        
        return alerts
    
    def get_alert_statistics(self) -> Dict:
        """
        Get alert system statistics.
        
        Returns:
            Dictionary of statistics
        """
        total = self.fatigue_metrics['total_alerts']
        suppressed = self.fatigue_metrics['suppressed_alerts']
        
        suppression_rate = (suppressed / (total + suppressed)) * 100 if (total + suppressed) > 0 else 0
        
        # Alert distribution by priority
        priority_dist = defaultdict(int)
        for alert in self.active_alerts.values():
            priority_dist[alert.priority.value] += 1
        
        # Alert distribution by type
        type_dist = defaultdict(int)
        for alert in self.active_alerts.values():
            type_dist[alert.alert_type.value] += 1
        
        # Mean time to resolution (for resolved alerts)
        resolved_alerts = [
            a for a in self.alert_history 
            if a.resolved and a.resolution_time
        ]
        
        if resolved_alerts:
            resolution_times = [
                (a.resolution_time - a.timestamp).total_seconds() 
                for a in resolved_alerts
            ]
            mttr = sum(resolution_times) / len(resolution_times)
        else:
            mttr = 0
        
        return {
            'active_alerts': len(self.active_alerts),
            'total_alerts': total,
            'suppressed_alerts': suppressed,
            'suppression_rate': round(suppression_rate, 2),
            'acknowledged_alerts': self.fatigue_metrics['acknowledged_alerts'],
            'resolved_alerts': self.fatigue_metrics['resolved_alerts'],
            'false_positives': self.fatigue_metrics['false_positives'],
            'mean_time_to_resolution': round(mttr, 2),
            'priority_distribution': dict(priority_dist),
            'type_distribution': dict(type_dist)
        }


def main():
    """Test the alert system."""
    print("Testing Alert System")
    print("=" * 50)
    
    alert_system = AlertSystem(dedup_window_seconds=60)
    
    # Test threshold alerts
    print("\n1. Creating threshold alerts...")
    alert1 = alert_system.create_threshold_alert(
        "US-East", "latency", 150.0, 100.0, is_above=True
    )
    
    alert2 = alert_system.create_threshold_alert(
        "EU", "error_rate", 5.5, 5.0, is_above=True
    )
    
    # Test anomaly alert
    print("\n2. Creating anomaly alert...")
    alert3 = alert_system.create_anomaly_alert(
        "APAC", "qps", 500000, 0.85, {'model': 'isolation_forest'}
    )
    
    # Test SLA violation
    print("\n3. Creating SLA violation alert...")
    alert4 = alert_system.create_sla_violation_alert(
        "US-West", "buffer_ratio", 89.5, 95.0
    )
    
    # Test deduplication
    print("\n4. Testing deduplication (should be suppressed)...")
    alert5 = alert_system.create_threshold_alert(
        "US-East", "latency", 155.0, 100.0, is_above=True
    )
    
    # Get active alerts
    print("\n5. Active alerts:")
    active = alert_system.get_active_alerts()
    for alert in active:
        print(f"   {alert.priority.value}: {alert.message}")
    
    # Acknowledge and resolve
    print("\n6. Resolving alerts...")
    if alert1:
        alert_system.acknowledge_alert(alert1.alert_id)
        alert_system.resolve_alert(alert1.alert_id)
    
    # Statistics
    print("\n" + "=" * 50)
    print("Statistics:")
    stats = alert_system.get_alert_statistics()
    print(f"  Active Alerts: {stats['active_alerts']}")
    print(f"  Total Alerts: {stats['total_alerts']}")
    print(f"  Suppression Rate: {stats['suppression_rate']:.1f}%")
    print(f"  MTTR: {stats['mean_time_to_resolution']:.1f}s")


if __name__ == "__main__":
    main()
