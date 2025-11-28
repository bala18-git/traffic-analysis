"""
Utility functions for video processing, visualization, and helper operations.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import os


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_video_info(video_path: str) -> Tuple[int, int, float, int]:
    """Get video properties: width, height, fps, total_frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    cap.release()
    return width, height, fps, total_frames


def scale_line_coordinates(line: List[Tuple[float, float]], 
                          width: int, height: int) -> List[Tuple[int, int]]:
    """Scale normalized line coordinates (0-1) to actual pixel coordinates."""
    return [
        (int(x * width), int(y * height))
        for x, y in line
    ]


def draw_detection_line(img: np.ndarray, line: List[Tuple[int, int]], 
                       color: Tuple[int, int, int] = (0, 255, 0), 
                       thickness: int = 2) -> np.ndarray:
    """Draw a detection line on the image."""
    cv2.line(img, line[0], line[1], color, thickness)
    return img


def draw_bounding_box(img: np.ndarray, bbox: Tuple[int, int, int, int],
                     label: str, color: Tuple[int, int, int] = (0, 255, 0),
                     thickness: int = 2) -> np.ndarray:
    """Draw bounding box with label on image."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label background
    (text_width, text_height), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )
    cv2.rectangle(img, (x1, y1 - text_height - 4), 
                 (x1 + text_width, y1), color, -1)
    
    # Draw label text
    cv2.putText(img, label, (x1, y1 - 2),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return img


def draw_track_id(img: np.ndarray, bbox: Tuple[int, int, int, int],
                 track_id: int, color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    """Draw track ID on bounding box."""
    x1, y1, x2, y2 = bbox
    label = f"ID: {track_id}"
    cv2.putText(img, label, (x1, y2 + 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """Get center point of bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def point_to_line_distance(point: Tuple[int, int], 
                          line: List[Tuple[int, int]]) -> float:
    """Calculate perpendicular distance from point to line segment."""
    x0, y0 = point
    x1, y1 = line[0]
    x2, y2 = line[1]
    
    # Vector from line start to end
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        # Line is a point
        return np.sqrt((x0 - x1)**2 + (y0 - y1)**2)
    
    # Vector from line start to point
    px = x0 - x1
    py = y0 - y1
    
    # Projection parameter
    t = max(0, min(1, (px * dx + py * dy) / (dx * dx + dy * dy)))
    
    # Closest point on line
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    # Distance
    return np.sqrt((x0 - closest_x)**2 + (y0 - closest_y)**2)


def line_crossed(point1: Tuple[int, int], point2: Tuple[int, int],
                line: List[Tuple[int, int]], threshold: float = 10.0) -> bool:
    """
    Check if trajectory from point1 to point2 crosses the detection line.
    Returns True if the line is crossed.
    """
    # Check if both points are on the same side
    x1, y1 = point1
    x2, y2 = point2
    lx1, ly1 = line[0]
    lx2, ly2 = line[1]
    
    # Line equation: ax + by + c = 0
    # Vector perpendicular to line
    dx = lx2 - lx1
    dy = ly2 - ly1
    
    if dx == 0 and dy == 0:
        return False
    
    # Normalize
    length = np.sqrt(dx*dx + dy*dy)
    if length == 0:
        return False
    
    # Perpendicular vector (normalized)
    nx = -dy / length
    ny = dx / length
    
    # Distance from line (signed)
    d1 = (x1 - lx1) * nx + (y1 - ly1) * ny
    d2 = (x2 - lx1) * nx + (y2 - ly1) * ny
    
    # Check if signs are different (crossed the line)
    if d1 * d2 < 0:
        # Check if crossing point is within line segment
        # Project points onto line direction
        t1 = ((x1 - lx1) * dx + (y1 - ly1) * dy) / (length * length)
        t2 = ((x2 - lx1) * dx + (y2 - ly1) * dy) / (length * length)
        
        # If either projection is within [0, 1], line is crossed
        if 0 <= t1 <= 1 or 0 <= t2 <= 1:
            return True
        
        # Check if line segment is between the two points
        if min(t1, t2) < 0 and max(t1, t2) > 1:
            return True
    
    return False


def create_output_dir(output_path: str) -> str:
    """Create output directory if it doesn't exist."""
    os.makedirs(output_path, exist_ok=True)
    return output_path


def get_video_filename(video_path: str) -> str:
    """Extract filename without extension from video path."""
    return os.path.splitext(os.path.basename(video_path))[0]

