# MIRAGE S.O.D
**Military Integrated Recognition and Analysis Grid for Enhanced Small Object Detection**

A real-time tactical surveillance and small-object detection prototype built with **FastAPI**, **OpenCV**, and **YOLOv8**, designed for defense/hazard monitoring scenarios, low-light enhancement, and pre-recorded surveillance video testing.

---

## Key Features
* **Real-Time Object Detection:** Live MJPEG video streaming with configurable confidence threshold (`conf`) and inference resolution (`640` vs `960` for smaller/distant objects).
* **Multi-Source Input Switching:** Seamless switching between live webcam feed and uploaded `.mp4` sample videos (including night/IR/thermal test footage).
* **Low-Light Enhancement (`Night Boost`):** Real-time contrast and brightness adjustment for dim or night environments.
* **Threat Filtering & Priority Alerts:** Target class filtering with `[HIGH ALERT]` vs `INFO` severity badges, browser audio alert beep, automatic snapshot capture, and a recent evidence gallery.

---

## Tech Stack
* **Backend & Streaming:** FastAPI, Uvicorn, Python (`python-multipart`, `pydantic`)
* **Computer Vision:** OpenCV (`cv2`), Ultralytics YOLOv8

---

## Setup & Run Locally
1. Clone the repository and enter the project folder:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```
2. Install dependencies:
   ```bash
   pip install fastapi uvicorn opencv-python ultralytics python-multipart pydantic
   ```
3. Start the server:
   ```bash
   uvicorn main:app --reload
   ```
4. Open the dashboard in your browser:
   ```text
   [http://127.0.0.1:8000](http://127.0.0.1:8000)
   ```

---

## Scope & Limitations (Prototype Notes)
* Built as an academic/tactical simulation dashboard using standard optical/video feeds; ground-penetrating detection requires dedicated subsurface sensors (such as GPR), and specialized thermal/IR sensors or custom-trained `.pt` threat weights can be integrated modularly.