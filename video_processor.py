"""
Main video processing pipeline.
"""

import cv2
import numpy as np
from typing import Optional, Dict, List
from tqdm import tqdm
import config
from detector import VehicleDetector
from tracker import VehicleTracker
from movement_classifier import MovementClassifier
from csv_exporter import CSVExporter
import utils


class VideoProcessor:
    """Main video processing pipeline."""
    
    def __init__(self, model_size: str = 'nano', device: str = 'cpu',
                 frame_skip: int = 1, annotate: bool = False):
        """
        Initialize video processor.
        
        Args:
            model_size: YOLOv8 model size
            device: Device to use ('cpu' or 'cuda')
            frame_skip: Process every Nth frame
            annotate: Whether to generate annotated video
        """
        self.detector = VehicleDetector(model_size=model_size, device=device)
        self.tracker = VehicleTracker()
        self.frame_skip = frame_skip
        self.annotate = annotate
        
        # Will be initialized when processing starts
        self.classifier = None
        self.exporter = CSVExporter(time_window=config.TIME_WINDOW)
        self.video_writer = None
        self.width = None
        self.height = None
        self.fps = None
    
    def process_video(self, video_path: str, output_dir: str, 
                     detection_lines: Optional[Dict] = None) -> str:
        """
        Process a single video file.
        
        Args:
            video_path: Path to input video
            output_dir: Output directory for CSV and annotated video
            detection_lines: Custom detection lines (uses config default if None)
        
        Returns:
            Path to output CSV file
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Initialize classifier
        if detection_lines is None:
            detection_lines = config.DETECTION_LINES
        
        self.classifier = MovementClassifier(detection_lines, self.width, self.height)
        
        # Initialize video writer if annotating
        if self.annotate:
            output_video_path = f"{output_dir}/{utils.get_video_filename(video_path)}_annotated.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                output_video_path, fourcc, self.fps, (self.width, self.height)
            )
        
        # Process frames
        frame_number = 0
        processed_frames = 0
        
        # Track completed vehicles to avoid double counting
        completed_tracks = set()
        
        with tqdm(total=total_frames, desc="Processing video") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames if needed
                if frame_number % self.frame_skip != 0:
                    frame_number += 1
                    pbar.update(1)
                    continue
                
                # Calculate timestamp
                timestamp = frame_number / self.fps if self.fps > 0 else frame_number * 0.033
                
                # Detect vehicles
                detections = self.detector.detect(frame)
                
                # Track vehicles
                tracked_objects = self.tracker.update(detections, frame)
                
                # Classify movements
                tracked_objects = self.classifier.update(tracked_objects, processed_frames)
                
                # Count completed movements
                for obj in tracked_objects:
                    track_id = obj['track_id']
                    movement = obj.get('movement')
                    vehicle_type = obj.get('vehicle_type', 'car')
                    
                    if movement and track_id not in completed_tracks:
                        # Vehicle completed a movement
                        self.exporter.add_count(timestamp, movement, vehicle_type, 1)
                        completed_tracks.add(track_id)
                
                # Annotate frame if requested
                if self.annotate:
                    annotated_frame = self._annotate_frame(frame, tracked_objects)
                    self.video_writer.write(annotated_frame)
                
                frame_number += 1
                processed_frames += 1
                pbar.update(1)
        
        # Cleanup
        cap.release()
        if self.video_writer:
            self.video_writer.release()
        
        # Export CSV
        csv_path = f"{output_dir}/{utils.get_video_filename(video_path)}.csv"
        self.exporter.aggregate_and_export(csv_path, self.fps)
        
        return csv_path
    
    def _annotate_frame(self, frame: np.ndarray, 
                       tracked_objects: List[dict]) -> np.ndarray:
        """
        Annotate frame with bounding boxes, track IDs, and detection lines.
        
        Args:
            frame: Input frame
            tracked_objects: List of tracked objects
        
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw detection lines
        detection_lines = self.classifier.get_detection_lines()
        for movement, line in detection_lines.items():
            # Color code by movement type
            if 'left' in movement:
                color = (0, 255, 255)  # Yellow
            elif 'straight' in movement:
                color = (0, 255, 0)  # Green
            elif 'right' in movement:
                color = (255, 0, 0)  # Blue
            else:  # uturn
                color = (255, 0, 255)  # Magenta
            
            annotated = utils.draw_detection_line(annotated, line, color, 2)
        
        # Draw tracked objects
        for obj in tracked_objects:
            bbox = obj['bbox']
            track_id = obj['track_id']
            vehicle_type = obj.get('vehicle_type', 'car')
            movement = obj.get('movement')
            
            # Color by vehicle type
            colors = {
                'bike': (255, 255, 0),
                'car': (0, 255, 0),
                'auto': (255, 165, 0),
                'bus': (0, 0, 255),
                'truck': (255, 0, 0)
            }
            color = colors.get(vehicle_type, (255, 255, 255))
            
            # Draw bounding box
            label = f"{vehicle_type}"
            if movement:
                label += f" ({movement})"
            
            annotated = utils.draw_bounding_box(annotated, bbox, label, color, 2)
            annotated = utils.draw_track_id(annotated, bbox, track_id, color)
        
        return annotated

