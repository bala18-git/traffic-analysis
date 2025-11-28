"""
ByteTrack multi-object tracking wrapper.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import config


class VehicleTracker:
    """Wrapper for ByteTrack multi-object tracking."""
    
    def __init__(self):
        """Initialize ByteTrack tracker."""
        try:
            from bytetrack import BYTETracker
            self.tracker = BYTETracker()
        except ImportError:
            # Fallback to a simple tracking implementation if ByteTrack not available
            print("Warning: ByteTrack not available, using simple tracker")
            self.tracker = None
            self._simple_tracker = SimpleTracker()
    
    def update(self, detections: List[dict], frame: np.ndarray) -> List[dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dictionaries from detector
            frame: Current frame (for visualization if needed)
        
        Returns:
            List of tracked objects, each with:
            - bbox: (x1, y1, x2, y2) bounding box
            - track_id: Unique track ID
            - vehicle_type: Vehicle type
            - confidence: Detection confidence
        """
        if self.tracker is None:
            return self._simple_tracker.update(detections, frame)
        
        # Convert detections to ByteTrack format
        dets = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            # ByteTrack expects [x1, y1, x2, y2, conf, class]
            dets.append([x1, y1, x2, y2, conf, 0])  # class=0 for vehicle
        
        if len(dets) == 0:
            dets = np.empty((0, 6))
        else:
            dets = np.array(dets)
        
        # Update tracker
        tracks = self.tracker.update(dets, frame)
        
        # Convert tracks back to our format
        tracked_objects = []
        for track in tracks:
            x1, y1, x2, y2 = track[:4]
            track_id = int(track[4])
            conf = track[5] if len(track) > 5 else 1.0
            
            # Find matching detection for vehicle type
            vehicle_type = self._find_vehicle_type(track[:4], detections)
            
            tracked_objects.append({
                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                'track_id': track_id,
                'vehicle_type': vehicle_type,
                'confidence': conf
            })
        
        return tracked_objects
    
    def _find_vehicle_type(self, bbox: np.ndarray, detections: List[dict]) -> str:
        """Find vehicle type for a tracked bbox by matching with detections."""
        tx1, ty1, tx2, ty2 = bbox
        t_center_x = (tx1 + tx2) / 2
        t_center_y = (ty1 + ty2) / 2
        
        best_match = None
        min_distance = float('inf')
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            d_center_x = (x1 + x2) / 2
            d_center_y = (y1 + y2) / 2
            
            distance = np.sqrt((t_center_x - d_center_x)**2 + (t_center_y - d_center_y)**2)
            
            if distance < min_distance:
                min_distance = distance
                best_match = det
        
        if best_match and min_distance < 50:  # Threshold for matching
            return best_match['vehicle_type']
        
        return 'car'  # Default fallback


class SimpleTracker:
    """Simple tracking implementation as fallback when ByteTrack is not available."""
    
    def __init__(self):
        self.tracks = {}  # track_id -> {'bbox': ..., 'vehicle_type': ..., 'age': ..., 'hits': ...}
        self.next_id = 1
        self.max_age = config.TRACKING_MAX_AGE
        self.min_hits = config.TRACKING_MIN_HITS
    
    def update(self, detections: List[dict], frame: np.ndarray) -> List[dict]:
        """Simple IoU-based tracking."""
        if len(detections) == 0:
            # Age all tracks
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id]['age'] += 1
                if self.tracks[track_id]['age'] > self.max_age:
                    del self.tracks[track_id]
            return []
        
        # Match detections to existing tracks using IoU
        matched = set()
        tracked_objects = []
        
        # Iterate over a copy of keys to avoid dictionary modification during iteration
        for track_id in list(self.tracks.keys()):
            track = self.tracks[track_id]
            best_iou = 0
            best_det_idx = -1
            
            for idx, det in enumerate(detections):
                if idx in matched:
                    continue
                
                iou = self._calculate_iou(track['bbox'], det['bbox'])
                if iou > best_iou and iou > 0.3:  # IoU threshold
                    best_iou = iou
                    best_det_idx = idx
            
            if best_det_idx >= 0:
                # Update track
                det = detections[best_det_idx]
                self.tracks[track_id]['bbox'] = det['bbox']
                self.tracks[track_id]['vehicle_type'] = det['vehicle_type']
                self.tracks[track_id]['age'] = 0
                self.tracks[track_id]['hits'] += 1
                matched.add(best_det_idx)
                
                if self.tracks[track_id]['hits'] >= self.min_hits:
                    tracked_objects.append({
                        'bbox': det['bbox'],
                        'track_id': track_id,
                        'vehicle_type': det['vehicle_type'],
                        'confidence': det['confidence']
                    })
            else:
                # Age track
                self.tracks[track_id]['age'] += 1
                if self.tracks[track_id]['age'] > self.max_age:
                    del self.tracks[track_id]
        
        # Create new tracks for unmatched detections
        for idx, det in enumerate(detections):
            if idx not in matched:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    'bbox': det['bbox'],
                    'vehicle_type': det['vehicle_type'],
                    'age': 0,
                    'hits': 1
                }
        
        return tracked_objects
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], 
                      bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union (IoU) of two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union

