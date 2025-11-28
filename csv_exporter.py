"""
CSV export functionality for traffic analysis results.
"""

import pandas as pd
from typing import List, Dict
from collections import defaultdict
import utils


class CSVExporter:
    """Export traffic analysis results to CSV format."""
    
    def __init__(self, time_window: float = 1.0):
        """
        Initialize CSV exporter.
        
        Args:
            time_window: Time window in seconds for aggregating counts
        """
        self.time_window = time_window
        self.data = []  # List of (timestamp, movement, class, count)
    
    def add_count(self, timestamp: float, movement: str, vehicle_class: str, count: int = 1):
        """
        Add a count entry.
        
        Args:
            timestamp: Timestamp in seconds
            movement: Movement type (e.g., 'NB_left')
            vehicle_class: Vehicle class (e.g., 'bike', 'car')
            count: Number of vehicles (default: 1)
        """
        self.data.append({
            'timestamp': timestamp,
            'movement': movement,
            'class': vehicle_class,
            'count': count
        })
    
    def aggregate_and_export(self, output_path: str, fps: float):
        """
        Aggregate counts by time window and export to CSV.
        
        Args:
            output_path: Path to output CSV file
            fps: Video frames per second
        """
        if not self.data:
            # Create empty CSV with headers
            df = pd.DataFrame(columns=['timestamp', 'movement', 'class', 'count'])
            df.to_csv(output_path, index=False)
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(self.data)
        
        # Round timestamps to time window
        df['time_bin'] = (df['timestamp'] / self.time_window).astype(int) * self.time_window
        
        # Aggregate by time_bin, movement, and class
        aggregated = df.groupby(['time_bin', 'movement', 'class']).agg({
            'count': 'sum'
        }).reset_index()
        
        # Format timestamp as HH:MM:SS
        aggregated['timestamp'] = aggregated['time_bin'].apply(utils.format_timestamp)
        
        # Select and reorder columns
        result = aggregated[['timestamp', 'movement', 'class', 'count']]
        
        # Sort by timestamp, then movement, then class
        result = result.sort_values(['timestamp', 'movement', 'class'])
        
        # Export to CSV
        result.to_csv(output_path, index=False)
    
    def export_raw(self, output_path: str):
        """
        Export raw data without aggregation (for debugging).
        
        Args:
            output_path: Path to output CSV file
        """
        if not self.data:
            df = pd.DataFrame(columns=['timestamp', 'movement', 'class', 'count'])
        else:
            df = pd.DataFrame(self.data)
            df['timestamp'] = df['timestamp'].apply(utils.format_timestamp)
            df = df.sort_values(['timestamp', 'movement', 'class'])
        
        df.to_csv(output_path, index=False)
    
    def clear(self):
        """Clear all data."""
        self.data = []


def create_summary_csv(counts_by_movement: Dict[str, Dict[str, int]], 
                      output_path: str):
    """
    Create a summary CSV with total counts per movement and class.
    
    Args:
        counts_by_movement: Dictionary of movement -> class -> count
        output_path: Path to output CSV file
    """
    rows = []
    for movement, class_counts in counts_by_movement.items():
        for vehicle_class, count in class_counts.items():
            rows.append({
                'movement': movement,
                'class': vehicle_class,
                'total_count': count
            })
    
    df = pd.DataFrame(rows)
    df = df.sort_values(['movement', 'class'])
    df.to_csv(output_path, index=False)

