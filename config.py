"""
Configuration file for traffic analysis system.
Defines detection lines, vehicle classes, and other parameters.
"""

# Vehicle classes for Indian traffic
VEHICLE_CLASSES = {
    'bike': ['motorcycle', 'bicycle'],
    'car': ['car', 'suv'],
    'auto': ['auto', '3-wheeler'],  # May need custom detection or heuristics
    'bus': ['bus'],
    'truck': ['truck', 'mini-truck']
}

# COCO class IDs to vehicle type mapping
# COCO classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
COCO_TO_VEHICLE = {
    1: 'bike',      # bicycle
    2: 'car',       # car
    3: 'bike',      # motorcycle
    5: 'bus',       # bus
    7: 'truck',     # truck
}

# Detection line configuration
# Each line is defined as [(x1, y1), (x2, y2)] for start and end points
# Lines should be placed at entry points (stop lines) for each approach
# Format: {direction}_{movement}: [(x1, y1), (x2, y2)]
# Directions: NB (Northbound), SB (Southbound), EB (Eastbound), WB (Westbound)
# Movements: left, straight, right, uturn

# Default detection lines (normalized coordinates 0-1, will be scaled to video dimensions)
# User should adjust these based on their intersection layout
DETECTION_LINES = {
    # Northbound approach
    'NB_left': [(0.3, 0.5), (0.4, 0.5)],      # Left turn line
    'NB_straight': [(0.45, 0.5), (0.55, 0.5)], # Straight line
    'NB_right': [(0.6, 0.5), (0.7, 0.5)],     # Right turn line
    'NB_uturn': [(0.75, 0.5), (0.85, 0.5)],   # U-turn line
    
    # Southbound approach
    'SB_left': [(0.6, 0.5), (0.7, 0.5)],
    'SB_straight': [(0.45, 0.5), (0.55, 0.5)],
    'SB_right': [(0.3, 0.5), (0.4, 0.5)],
    'SB_uturn': [(0.15, 0.5), (0.25, 0.5)],
    
    # Eastbound approach
    'EB_left': [(0.5, 0.3), (0.5, 0.4)],
    'EB_straight': [(0.5, 0.45), (0.5, 0.55)],
    'EB_right': [(0.5, 0.6), (0.5, 0.7)],
    'EB_uturn': [(0.5, 0.75), (0.5, 0.85)],
    
    # Westbound approach
    'WB_left': [(0.5, 0.6), (0.5, 0.7)],
    'WB_straight': [(0.5, 0.45), (0.5, 0.55)],
    'WB_right': [(0.5, 0.3), (0.5, 0.4)],
    'WB_uturn': [(0.5, 0.15), (0.5, 0.25)],
}

# Detection parameters
DETECTION_CONFIDENCE_THRESHOLD = 0.25
TRACKING_MIN_HITS = 3  # Minimum frames a track must exist to be counted
TRACKING_MAX_AGE = 30  # Maximum frames a track can be lost before deletion

# Time window for aggregation (seconds)
TIME_WINDOW = 1.0

# Model configuration
MODEL_SIZE = 'nano'  # Options: nano, small, medium, large
DEVICE = 'cpu'  # 'cpu' or 'cuda'

# Frame processing
FRAME_SKIP = 1  # Process every Nth frame (1 = all frames, 2 = every other frame, etc.)

def load_config_from_json(config_path):
    """Load configuration from JSON file if provided."""
    import json
    import os
    
    if not os.path.exists(config_path):
        return None
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Update detection lines if provided
    if 'detection_lines' in config:
        global DETECTION_LINES
        DETECTION_LINES = config['detection_lines']
    
    # Update other parameters if provided
    if 'detection_confidence_threshold' in config:
        global DETECTION_CONFIDENCE_THRESHOLD
        DETECTION_CONFIDENCE_THRESHOLD = config['detection_confidence_threshold']
    
    if 'time_window' in config:
        global TIME_WINDOW
        TIME_WINDOW = config['time_window']
    
    return config

