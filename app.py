
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import pandas as pd

from ultralytics import YOLO


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="TrafficAI | Intelligent Traffic Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080F1D;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background: #101B2D;
    border-right: 1px solid #24334A;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F1F5F9;
}

.hero {
    background: linear-gradient(120deg, #102B4C, #102039, #101827);
    border: 1px solid #24476B;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 5px;
}

.hero p {
    color: #A8BED6;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #F1F5F9;
    margin: 20px 0 15px 0;
}

.stat-card {
    background: linear-gradient(145deg, #17263B, #101B2D);
    border: 1px solid #263B56;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.stat-label {
    color: #9FB2C9;
    font-size: 13px;
    font-weight: 500;
}

.stat-value {
    color: #38BDF8;
    font-size: 30px;
    font-weight: 800;
    margin-top: 7px;
}

.stat-icon {
    font-size: 22px;
    margin-bottom: 7px;
}

.info-card {
    background: #111F33;
    border: 1px solid #263B56;
    border-radius: 15px;
    padding: 22px;
    min-height: 150px;
}

.info-card h3 {
    color: #38BDF8;
    font-size: 17px;
}

.info-card p {
    color: #A8B8CC;
    font-size: 14px;
}

.badge {
    display: inline-block;
    background: #123B39;
    color: #5EEAD4;
    border-radius: 20px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}

div.stButton > button {
    background: linear-gradient(90deg, #0284C7, #2563EB);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0369A1, #1D4ED8);
    border: none;
    color: white;
}

div[data-testid="stMetric"] {
    background: #142238;
    border: 1px solid #263B56;
    padding: 16px;
    border-radius: 13px;
}

div[data-testid="stMetricValue"] {
    color: #38BDF8;
}

div[data-testid="stMetricLabel"] {
    color: #A8BED6;
}

.stProgress > div > div > div {
    background-color: #38BDF8;
}

hr {
    border-color: #263B56;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# CONSTANTS
# ==========================================

CLASS_MAPPING = {
    2: "Cars",
    3: "Motorcycles",
    5: "Buses",
    7: "Trucks"
}

VEHICLE_ICONS = {
    "Cars": "🚗",
    "Motorcycles": "🏍️",
    "Buses": "🚌",
    "Trucks": "🚚"
}


# ==========================================
# REUSABLE FUNCTIONS
# ==========================================

def show_stat(label, value, icon):

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">{icon}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def show_vehicle_chart(counts):

    chart_data = pd.DataFrame({
        "Vehicle": list(counts.keys()),
        "Count": list(counts.values())
    })

    st.bar_chart(
        chart_data.set_index("Vehicle"),
        color="#38BDF8"
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🚦 TrafficAI")

    st.caption("INTELLIGENT TRAFFIC MONITORING")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Image Detection",
            "Video Detection",
            "About TrafficAI"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    st.caption(
        "Higher confidence means fewer, "
        "but generally more certain, detections."
    )

    st.divider()

    st.markdown("### 🧠 AI Model")

    st.markdown(
        '<span class="badge">● Model Loaded</span>',
        unsafe_allow_html=True
    )

    st.write("**YOLOv11n**")
    st.write("**Tracker:** ByteTrack")

    st.divider()

    st.caption("TrafficAI | Version 1.0")


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="badge">AI POWERED COMPUTER VISION</div>
    <h1>Traffic Intelligence Platform</h1>
    <p>
        Detect, track and analyze vehicles using
        advanced deep learning and computer vision.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🖼️ Image Detection</h3>
            <p>
                Identify and classify vehicles in
                uploaded road images using YOLOv11.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>🎥 Video Tracking</h3>
            <p>
                Detect and track vehicles across
                video frames using ByteTrack.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Traffic Analytics</h3>
            <p>
                Analyze vehicle categories and
                estimated unique vehicle counts.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">System Information</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        show_stat("Detection Model", "YOLOv11n", "🧠")

    with b:
        show_stat("Tracking Algorithm", "ByteTrack", "🎯")

    with c:
        show_stat("Supported Classes", "4", "🚘")

    st.divider()

    st.info(
        "Select Image Detection or Video Detection "
        "from the sidebar to start analyzing traffic."
    )


# ==========================================
# IMAGE DETECTION
# ==========================================

elif page == "Image Detection":

    st.markdown(
        '<div class="section-title">🖼️ Vehicle Image Detection</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a road image to identify and classify vehicles."
    )

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:

        image_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            np.uint8
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Could not read the uploaded image.")

        else:

            st.markdown("### Uploaded Image")

            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )

            if st.button(
                "🔍 Analyze Image",
                use_container_width=True
            ):

                with st.spinner("Analyzing image with YOLOv11..."):

                    results = model.predict(
                        source=image,
                        conf=confidence,
                        classes=[2, 3, 5, 7],
                        verbose=False
                    )

                    result = results[0]

                    annotated = result.plot()

                    counts = {
                        "Cars": 0,
                        "Motorcycles": 0,
                        "Buses": 0,
                        "Trucks": 0
                    }

                    if result.boxes is not None:

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            if class_id in CLASS_MAPPING:

                                vehicle = CLASS_MAPPING[class_id]
                                counts[vehicle] += 1

                total = sum(counts.values())

                st.success("Image analysis completed!")

                st.markdown("### Detection Output")

                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    use_container_width=True
                )

                st.markdown("### 📊 Detection Statistics")

                cols = st.columns(5)

                metrics = [
                    ("Total Vehicles", total),
                    ("Cars", counts["Cars"]),
                    ("Motorcycles", counts["Motorcycles"]),
                    ("Buses", counts["Buses"]),
                    ("Trucks", counts["Trucks"])
                ]

                for col, (label, value) in zip(cols, metrics):

                    with col:
                        st.metric(label, value)

                st.markdown("### Vehicle Distribution")

                show_vehicle_chart(counts)

                output_image = cv2.imencode(
                    ".jpg",
                    annotated
                )[1].tobytes()

                st.download_button(
                    "⬇️ Download Detection Image",
                    data=output_image,
                    file_name="TrafficAI_Detection.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

    else:

        st.info("Upload an image to begin vehicle detection.")


# ==========================================
# VIDEO DETECTION
# ==========================================

elif page == "Video Detection":

    st.markdown(
        '<div class="section-title">🎥 Video Detection & Tracking</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a road video to detect, classify and track vehicles."
    )

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button(
            "🚀 Start Traffic Analysis",
            use_container_width=True
        ):

            input_path = None
            output_path = None

            try:

                suffix = os.path.splitext(
                    uploaded_video.name
                )[1].lower()

                if suffix not in [".mp4", ".avi", ".mov"]:
                    suffix = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_input:

                    temp_input.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_input.name

                output_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                )

                output_path = output_file.name
                output_file.close()

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise ValueError("Unable to open the uploaded video.")

                fps = cap.get(cv2.CAP_PROP_FPS)

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                if fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
                    raise ValueError("Invalid or unsupported video properties.")

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                out = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not out.isOpened():
                    raise ValueError("Could not initialize video writer.")

                tracked_vehicles = {
                    "Cars": set(),
                    "Motorcycles": set(),
                    "Buses": set(),
                    "Trucks": set()
                }

                progress = st.progress(0)

                status = st.empty()

                start_time = time.time()

                processed_frames = 0

                try:

                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        results = model.track(
                            source=frame,
                            persist=True,
                            tracker="bytetrack.yaml",
                            conf=confidence,
                            classes=[2, 3, 5, 7],
                            verbose=False
                        )

                        result = results[0]

                        annotated = result.plot()

                        out.write(annotated)

                        if (
                            result.boxes is not None
                            and result.boxes.id is not None
                        ):

                            ids = result.boxes.id.int().cpu().tolist()

                            class_ids = (
                                result.boxes.cls.int().cpu().tolist()
                            )

                            for track_id, class_id in zip(ids, class_ids):

                                if class_id in CLASS_MAPPING:

                                    vehicle = CLASS_MAPPING[class_id]

                                    tracked_vehicles[vehicle].add(track_id)

                        processed_frames += 1

                        progress.progress(
                            min(processed_frames / total_frames, 1.0)
                        )

                        status.text(
                            f"Processing: {processed_frames} / {total_frames} frames"
                        )

                finally:

                    cap.release()
                    out.release()

                processing_time = time.time() - start_time

                if processed_frames == 0 or not os.path.exists(output_path):
                    raise ValueError("No frames were successfully processed.")

                if os.path.getsize(output_path) == 0:
                    raise ValueError("The output video is empty.")

                total_vehicles = sum(
                    len(ids) for ids in tracked_vehicles.values()
                )

                progress.progress(1.0)

                status.success("Traffic analysis completed successfully!")

                st.success("Your processed video is ready!")

                st.markdown("### 📊 Traffic Analysis Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Unique Tracked Vehicles", total_vehicles)

                with col2:
                    st.metric("Frames Processed", processed_frames)

                with col3:
                    st.metric(
                        "Processing Time",
                        f"{processing_time:.1f} sec"
                    )

                st.markdown("### 🚘 Vehicle Classification")

                cols = st.columns(4)

                for col, (vehicle, ids) in zip(
                    cols, tracked_vehicles.items()
                ):

                    with col:
                        st.metric(
                            f"{VEHICLE_ICONS[vehicle]} {vehicle}",
                            len(ids)
                        )

                st.markdown("### Vehicle Distribution")

                show_vehicle_chart({
                    vehicle: len(ids)
                    for vehicle, ids in tracked_vehicles.items()
                })

                st.divider()

                st.markdown("### 🎬 Processed Video")

                with open(output_path, "rb") as video_file:

                    video_bytes = video_file.read()

                st.video(video_bytes)

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="TrafficAI_Output.mp4",
                    mime="video/mp4",
                    use_container_width=True
                )

            except Exception as e:

                st.error(f"Video processing failed: {e}")

            finally:

                for path in [input_path, output_path]:

                    if path and os.path.exists(path):
                        os.remove(path)

    else:

        st.info("Upload a video to begin traffic monitoring.")


# ==========================================
# ABOUT
# ==========================================

elif page == "About TrafficAI":

    st.markdown(
        '<div class="section-title">About TrafficAI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>🚦 Intelligent Traffic Monitoring</h3>
        <p>
        TrafficAI is a computer vision project designed to
        detect, classify and track vehicles in road images
        and videos.
        </p>
        <p>
        It combines deep learning-based object detection
        with multi-object tracking to provide traffic
        analysis and vehicle statistics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    technologies = [
        ("🧠", "YOLOv11", "Object detection"),
        ("🎯", "ByteTrack", "Multi-object tracking"),
        ("🔥", "PyTorch", "Deep learning framework"),
        ("📷", "OpenCV", "Image and video processing"),
        ("🐍", "Python", "Core programming language"),
        ("🌐", "Streamlit", "Web application framework")
    ]

    for icon, name, description in technologies:

        st.markdown(f"""
        <div class="info-card" style="min-height:70px; margin-bottom:10px;">
            <h3>{icon} {name}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Supported Vehicle Categories")

    cols = st.columns(4)

    for col, vehicle in zip(
        cols,
        ["Cars", "Motorcycles", "Buses", "Trucks"]
    ):

        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-icon">{VEHICLE_ICONS[vehicle]}</div>
                <div class="stat-label">{vehicle}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    st.caption(
        "TrafficAI is an educational prototype. "
        "Tracking results are estimates and may contain ID switches."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:10px;">
        <b style="color:#38BDF8;">TRAFFICAI</b>
        &nbsp; | &nbsp; Intelligent Traffic Monitoring System
        <br>
        <small>Powered by YOLOv11 • ByteTrack • OpenCV • Streamlit</small>
    </div>
    """,
    unsafe_allow_html=True
)
