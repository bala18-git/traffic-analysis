"""
Movement classification using virtual detection lines.
"""

from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import config
import utils


class MovementClassifier:
    """Classify vehicle movements based on virtual detection lines."""
    
    def __init__(self, detection_lines: Dict[str, List[Tuple[float, float]]], 
                 width: int, height: int):
        """
        Initialize movement classifier.
        
        Args:
            detection_lines: Dictionary of movement -> line coordinates (normalized)
            width: Video width in pixels
            height: Video height in pixels
        """
        self.detection_lines = {}
        self.width = width
        self.height = height
        
        # Scale line coordinates to pixel space
        for movement, line in detection_lines.items():
            self.detection_lines[movement] = utils.scale_line_coordinates(
                line, width, height
            )
        
        # Track vehicle trajectories: track_id -> list of (frame, center_point)
        self.trajectories = defaultdict(list)
        
        # Track which lines have been crossed: track_id -> set of movements
        self.crossed_lines = defaultdict(set)
        
        # Track completed movements: track_id -> movement
        self.completed_movements = {}
    
    def update(self, tracked_objects: List[dict], frame_number: int) -> List[dict]:
        """
        Update classifier with new tracked objects.
        
        Args:
            tracked_objects: List of tracked objects from tracker
            frame_number: Current frame number
        
        Returns:
            List of tracked objects with movement classification added
        """
        # Update trajectories
        for obj in tracked_objects:
            track_id = obj['track_id']
            bbox = obj['bbox']
            center = utils.get_bbox_center(bbox)
            self.trajectories[track_id].append((frame_number, center))
        
        # Check for line crossings
        for obj in tracked_objects:
            track_id = obj['track_id']
            
            # Skip if already classified
            if track_id in self.completed_movements:
                obj['movement'] = self.completed_movements[track_id]
                continue
            
            # Get trajectory for this track
            trajectory = self.trajectories[track_id]
            
            if len(trajectory) < 2:
                continue
            
            # Check if trajectory crosses any detection line
            movement = self._classify_movement(track_id, trajectory)
            
            if movement:
                obj['movement'] = movement
                self.completed_movements[track_id] = movement
            else:
                obj['movement'] = None
        
        # Clean up old trajectories (keep last N frames)
        max_trajectory_length = 100
        for track_id in list(self.trajectories.keys()):
            if len(self.trajectories[track_id]) > max_trajectory_length:
                self.trajectories[track_id] = self.trajectories[track_id][-max_trajectory_length:]
        
        return tracked_objects
    
    def _classify_movement(self, track_id: int, 
                          trajectory: List[Tuple[int, Tuple[int, int]]]) -> Optional[str]:
        """
        Classify movement based on trajectory crossing detection lines.
        
        Args:
            track_id: Track ID
            trajectory: List of (frame_number, (x, y)) points
        
        Returns:
            Movement string (e.g., 'NB_left') or None
        """
        if len(trajectory) < 2:
            return None
        
        # Check each detection line
        for movement, line in self.detection_lines.items():
            # Skip if already crossed this line
            if movement in self.crossed_lines[track_id]:
                continue
            
            # Check if trajectory crosses this line
            for i in range(len(trajectory) - 1):
                frame1, point1 = trajectory[i]
                frame2, point2 = trajectory[i + 1]
                
                if utils.line_crossed(point1, point2, line):
                    # Line crossed! This is the movement
                    self.crossed_lines[track_id].add(movement)
                    return movement
        
        return None
    
    def cleanup_track(self, track_id: int):
        """Clean up data for a track that is no longer active."""
        if track_id in self.trajectories:
            del self.trajectories[track_id]
        if track_id in self.crossed_lines:
            del self.crossed_lines[track_id]
        if track_id in self.completed_movements:
            del self.completed_movements[track_id]
    
    def get_detection_lines(self) -> Dict[str, List[Tuple[int, int]]]:
        """Get scaled detection lines for visualization."""
        return self.detection_lines

