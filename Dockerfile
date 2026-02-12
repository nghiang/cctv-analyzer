FROM python:3.10-slim
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ .

# Pre-download YOLO26n weights at build time
RUN python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"

# Pre-download MediaPipe Pose Landmarker model
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', '/app/pose_landmarker_lite.task'); print('Pose model downloaded')"

ENTRYPOINT ["python", "main.py"]
CMD ["--input", "/data", "--output", "/data/output"]
