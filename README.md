# 🚦 TrafficAI – AI-Powered Traffic Monitoring System

Live at: https://trafficai-lcz9zewnyar8bd4zrghhjv.streamlit.app/

TrafficAI is an AI-powered traffic monitoring system built using **YOLOv11 and computer vision** to detect, track, and count vehicles in images and videos.

## 🌟 Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks.
- **Object Tracking:** Tracks detected vehicles across video frames using ByteTrack.
- **Vehicle Counting:** Counts detected vehicles and tracks unique vehicle IDs.
- **Image Analysis:** Upload images and view AI-generated vehicle detections.
- **Video Analysis:** Upload videos for vehicle detection and tracking.
- **Interactive Dashboard:** Visualizes detection results and vehicle statistics.
- **Download Results:** Download annotated images and processed videos.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv11 | Object detection |
| Ultralytics | YOLO implementation |
| OpenCV | Image and video processing |
| ByteTrack | Object tracking |
| Streamlit | Web application interface |
| NumPy | Numerical operations |
| Pandas | Data handling |

## 🧠 How It Works

1. The user uploads an image or video.
2. YOLOv11 processes the input and detects vehicles.
3. ByteTrack assigns tracking IDs to detected vehicles in videos.
4. The system counts vehicles and generates annotated outputs.
5. Results and statistics are displayed through the Streamlit dashboard.

## 📂 Project Structure

```text
TrafficAI/
│
├── app.py
├── yolo11n.pt
├── requirements.txt
├── packages.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sanket25160/trafficai.git
```

### 2. Navigate to the project directory

```bash
cd trafficai
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
``
