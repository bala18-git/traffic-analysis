"""
YOLOv8 vehicle detection wrapper.
"""

from ultralytics import YOLO
import numpy as np
from typing import List, Tuple, Optional
import config


class VehicleDetector:
    """Wrapper for YOLOv8 vehicle detection."""
    
    def __init__(self, model_size: str = 'nano', device: str = 'cpu'):
        """
        Initialize YOLOv8 detector.
        
        Args:
            model_size: Model size ('nano', 'small', 'medium', 'large')
            device: Device to use ('cpu' or 'cuda')
        """
        self.model_size = model_size
        self.device = device
        
        # Map model size to YOLOv8 single-letter codes
        size_map = {
            'nano': 'n',
            'small': 's',
            'medium': 'm',
            'large': 'l'
        }
        yolo_size = size_map.get(model_size, 'n')  # Default to nano
        model_name = f'yolov8{yolo_size}.pt'
        self.model = YOLO(model_name)
        self.model.to(device)
        
    def detect(self, frame: np.ndarray, conf_threshold: float = None) -> List[dict]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: Input frame (BGR format)
            conf_threshold: Confidence threshold (uses config default if None)
        
        Returns:
            List of detections, each with:
            - bbox: (x1, y1, x2, y2) bounding box coordinates
            - confidence: Detection confidence score
            - class_id: COCO class ID
            - vehicle_type: Mapped vehicle type (bike, car, auto, bus, truck)
        """
        if conf_threshold is None:
            conf_threshold = config.DETECTION_CONFIDENCE_THRESHOLD
        
        # Run YOLOv8 detection
        results = self.model(frame, conf=conf_threshold, verbose=False)
        
        detections = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # Get bounding box coordinates
                box = boxes[i]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get confidence and class
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Map COCO class to vehicle type
                vehicle_type = self._map_class_to_vehicle(class_id)
                
                # Only include vehicle detections (skip person, etc.)
                if vehicle_type is not None:
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': confidence,
                        'class_id': class_id,
                        'vehicle_type': vehicle_type
                    })
        
        return detections
    
    def _map_class_to_vehicle(self, coco_class_id: int) -> Optional[str]:
        """
        Map COCO class ID to vehicle type.
        
        Args:
            coco_class_id: COCO dataset class ID
        
        Returns:
            Vehicle type string or None if not a vehicle
        """
        return config.COCO_TO_VEHICLE.get(coco_class_id)
    
    def detect_auto_heuristic(self, detection: dict, frame: np.ndarray) -> str:
        """
        Heuristic to identify 3-wheelers (autos) based on bounding box aspect ratio.
        This is a fallback since COCO doesn't have 3-wheeler class.
        
        Args:
            detection: Detection dictionary
            frame: Input frame for additional context
        
        Returns:
            Updated vehicle type (may change 'car' to 'auto' if heuristic matches)
        """
        x1, y1, x2, y2 = detection['bbox']
        width = x2 - x1
        height = y2 - y1
        
        if width == 0 or height == 0:
            return detection['vehicle_type']
        
        aspect_ratio = width / height
        
        # 3-wheelers typically have different aspect ratios
        # This is a simple heuristic - may need tuning based on actual data
        if detection['vehicle_type'] == 'car' and 1.2 <= aspect_ratio <= 1.8:
            # Could be a 3-wheeler, but we'll keep as car for now
            # More sophisticated heuristics could be added here
            pass
        
        return detection['vehicle_type']

