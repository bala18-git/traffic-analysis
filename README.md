# AI Traffic Analysis System for Signalised Intersections

A Python-based video processing pipeline that automatically counts vehicles by type and turning movements at signalised intersections.

## Features

- **Vehicle Detection**: Uses YOLOv8 (nano/small model) optimized for CPU
- **Multi-Object Tracking**: ByteTrack for robust vehicle tracking across frames
- **Movement Classification**: Virtual detection lines to classify turning movements (left/straight/right/U-turn)
- **Vehicle Classification**: Detects bikes, cars, autos (3-wheelers), buses, and trucks
- **CSV Export**: Generates one CSV per video with timestamp, movement, class, and count

## Installation

### Using uv (Recommended)

1. Install [uv](https://github.com/astral-sh/uv) if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Install dependencies and create virtual environment:
```bash
uv sync
```

This will:
- Create a virtual environment (if it doesn't exist)
- Install all dependencies from `pyproject.toml`
- Generate a lock file (`uv.lock`)

**Note:** ByteTrack is optional. The system includes a built-in SimpleTracker that works without ByteTrack. If you want to use ByteTrack, you can install it manually:
```bash
uv pip install bytetrack
```

### Using pip (Alternative)

1. Install Python 3.8 or higher
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Process a single video:
```bash
uv run python main.py --video path/to/video.mp4 --config config.json
```

Or if using pip:
```bash
python main.py --video path/to/video.mp4 --config config.json
```

### Process multiple videos:
```bash
uv run python main.py --batch videos/ --output output/
```

### Options:
- `--video`: Path to input video file
- `--batch`: Directory containing multiple videos
- `--output`: Output directory for CSVs and annotated videos (default: `output/`)
- `--config`: Path to configuration file (optional, uses defaults if not provided)
- `--model`: YOLOv8 model size (nano/small/medium, default: nano)
- `--annotate`: Generate annotated video (default: False)
- `--time-window`: Time window for aggregation in seconds (default: 1)

## Configuration

Edit `config.py` to adjust:
- Detection line coordinates for each approach (NB, SB, EB, WB)
- Vehicle class mappings
- Detection thresholds

## Output Format

CSV files contain the following columns:
- `timestamp`: Time in HH:MM:SS format
- `movement`: Movement type (e.g., NB_left, SB_straight, EB_right, WB_uturn)
- `class`: Vehicle class (bike, car, auto, bus, truck)
- `count`: Number of vehicles in that time window

## Project Structure

```
traffic_analysis/
├── main.py                 # Main entry point
├── config.py               # Configuration
├── detector.py             # YOLOv8 detection wrapper
├── tracker.py              # ByteTrack tracking wrapper
├── movement_classifier.py  # Movement classification
├── video_processor.py      # Main processing pipeline
├── csv_exporter.py         # CSV export
├── utils.py                # Helper functions
├── pyproject.toml           # uv/pip project configuration
├── requirements.txt        # Dependencies (for pip users)
├── example_config.json     # Example configuration file
└── README.md               # This file
```

## Notes

- Detection lines need to be configured per intersection/video
- The system is optimized for CPU but can use GPU if available
- Frame skipping can be enabled for faster processing on long videos

