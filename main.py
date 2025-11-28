"""
Main entry point for traffic analysis system.
"""

import argparse
import os
import sys
from pathlib import Path
import json
import config
from video_processor import VideoProcessor
import utils


def process_single_video(video_path: str, output_dir: str, args):
    """Process a single video file."""
    print(f"\nProcessing video: {video_path}")
    
    # Load custom config if provided
    detection_lines = None
    if args.config:
        custom_config = config.load_config_from_json(args.config)
        if custom_config and 'detection_lines' in custom_config:
            detection_lines = custom_config['detection_lines']
    
    # Create processor
    processor = VideoProcessor(
        model_size=args.model,
        device=args.device,
        frame_skip=args.frame_skip,
        annotate=args.annotate
    )
    
    # Process video
    try:
        csv_path = processor.process_video(
            video_path, 
            output_dir,
            detection_lines=detection_lines
        )
        print(f"✓ CSV exported to: {csv_path}")
        if args.annotate:
            print(f"✓ Annotated video saved to output directory")
        return csv_path
    except Exception as e:
        print(f"✗ Error processing video: {e}")
        return None


def process_batch(video_dir: str, output_dir: str, args):
    """Process multiple videos in a directory."""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    video_files = []
    for ext in video_extensions:
        video_files.extend(Path(video_dir).glob(f'*{ext}'))
        video_files.extend(Path(video_dir).glob(f'*{ext.upper()}'))
    
    if not video_files:
        print(f"No video files found in {video_dir}")
        return
    
    print(f"Found {len(video_files)} video file(s)")
    
    successful = 0
    failed = 0
    
    for video_path in video_files:
        result = process_single_video(str(video_path), output_dir, args)
        if result:
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*50}")
    print(f"Processing complete: {successful} successful, {failed} failed")


def main():
    parser = argparse.ArgumentParser(
        description='AI Traffic Analysis System for Signalised Intersections'
    )
    
    parser.add_argument(
        '--video',
        type=str,
        help='Path to input video file'
    )
    
    parser.add_argument(
        '--batch',
        type=str,
        help='Directory containing multiple videos to process'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        help='Output directory for CSVs and annotated videos (default: output/)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        help='Path to JSON configuration file (optional)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='nano',
        choices=['nano', 'small', 'medium', 'large'],
        help='YOLOv8 model size (default: nano)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use (default: cpu)'
    )
    
    parser.add_argument(
        '--annotate',
        action='store_true',
        help='Generate annotated video with bounding boxes and detection lines'
    )
    
    parser.add_argument(
        '--frame-skip',
        type=int,
        default=1,
        help='Process every Nth frame (default: 1, process all frames)'
    )
    
    parser.add_argument(
        '--time-window',
        type=float,
        default=None,
        help='Time window in seconds for aggregation (default: from config)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.video and not args.batch:
        parser.error("Either --video or --batch must be specified")
    
    if args.video and args.batch:
        parser.error("Cannot specify both --video and --batch")
    
    # Update time window if provided
    if args.time_window:
        config.TIME_WINDOW = args.time_window
    
    # Create output directory
    output_dir = utils.create_output_dir(args.output)
    
    # Process video(s)
    if args.video:
        if not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            sys.exit(1)
        process_single_video(args.video, output_dir, args)
    else:
        if not os.path.exists(args.batch):
            print(f"Error: Directory not found: {args.batch}")
            sys.exit(1)
        process_batch(args.batch, output_dir, args)


if __name__ == '__main__':
    main()

