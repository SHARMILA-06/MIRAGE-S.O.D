from datetime import datetime
import os
import time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import cv2
from ultralytics import YOLO

app = FastAPI(title="AI Surveillance & Object Tracking Dashboard")

# Fast testing-ku yolov8n.pt; accuracy-ku yolov8s.pt use pannalam
model = YOLO("yolov8n.pt")

# Snapshots save panra folder
SNAPSHOT_DIR = "snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Camera & shared state
cap = None
camera_active = True
latest_counts = {}
alerts = []
last_alert_time = 0
ALERT_COOLDOWN_SECONDS = 5
target_object = "person"
latest_frame = None


class FilterRequest(BaseModel):
    target: str


def open_camera():
    global cap, camera_active
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
    camera_active = cap is not None and cap.isOpened()
    return camera_active


def close_camera():
    global cap, camera_active, latest_frame
    camera_active = False
    latest_frame = None
    if cap is not None:
        if cap.isOpened():
            cap.release()
        cap = None


def save_snapshot(frame, prefix="snap"):
    filename = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S.jpg")
    filepath = os.path.join(SNAPSHOT_DIR, filename)
    cv2.imwrite(filepath, frame)
    return filename


def generate_frames():
    global cap, camera_active, latest_counts, alerts, last_alert_time, latest_frame, target_object

    if camera_active and (cap is None or not cap.isOpened()):
        open_camera()

    while True:
        if not camera_active or cap is None or not cap.isOpened():
            time.sleep(0.2)
            continue

        success, frame = cap.read()
        if not success:
            time.sleep(0.1)
            continue

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
        latest_frame = annotated_frame.copy()

        # Current frame object counts
        counts = {}
        for cls_id in results[0].boxes.cls:
            label = model.names[int(cls_id)]
            counts[label] = counts.get(label, 0) + 1

        latest_counts = counts

        # Target object check panrom
        current_filter = target_object.lower()
        triggered_label = None
        triggered_count = 0

        if current_filter == "all" and len(counts) > 0:
            triggered_label, triggered_count = next(iter(counts.items()))
        elif current_filter != "all" and counts.get(current_filter, 0) > 0:
            triggered_label = current_filter
            triggered_count = counts[current_filter]

        # Cooldown-oda alert + snapshot save panrom
        now = time.time()
        if triggered_label is not None and (now - last_alert_time) >= ALERT_COOLDOWN_SECONDS:
            last_alert_time = now
            timestamp = datetime.now().strftime("%H:%M:%S")
            snap_name = save_snapshot(annotated_frame, prefix=triggered_label)
            alerts.insert(
                0,
                f"[{timestamp}] 🚨 {triggered_label} detected ({triggered_count}) — saved {snap_name}",
            )
            alerts = alerts[:15]

        ret, buffer = cv2.imencode(".jpg", annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    return """
    <!DOCTYPE html>
    <html>
        <head>
            <title>AI Surveillance Dashboard</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background-color: #0f172a;
                    color: #f8fafc;
                    margin: 0;
                    padding: 24px;
                }
                h1 { margin-bottom: 6px; }
                .subtitle { color: #94a3b8; margin-top: 0; }
                .grid {
                    display: flex;
                    gap: 24px;
                    flex-wrap: wrap;
                    align-items: flex-start;
                    margin-top: 20px;
                }
                .card {
                    background: #1e293b;
                    border: 1px solid #334155;
                    border-radius: 10px;
                    padding: 16px;
                }
                .video-card img {
                    border-radius: 8px;
                    display: block;
                    max-width: 100%;
                    background: #000;
                }
                .side-panel {
                    width: 340px;
                }
                ul {
                    list-style: none;
                    padding: 0;
                    margin: 8px 0 0 0;
                }
                li {
                    background: #0f172a;
                    border: 1px solid #334155;
                    padding: 8px 10px;
                    border-radius: 6px;
                    margin-bottom: 8px;
                    font-size: 14px;
                }
                .muted { color: #94a3b8; font-size: 14px; }
                button, select {
                    padding: 8px 10px;
                    border-radius: 6px;
                    font-size: 14px;
                    margin-bottom: 8px;
                }
                select {
                    background: #0f172a;
                    color: #f8fafc;
                    border: 1px solid #475569;
                }
                button {
                    background: #2563eb;
                    color: white;
                    border: none;
                    cursor: pointer;
                }
                button:hover { background: #1d4ed8; }
                button.stop-btn { background: #dc2626; }
                button.stop-btn:hover { background: #b91c1c; }
                button.start-btn { background: #16a34a; }
                button.start-btn:hover { background: #15803d; }
                .row {
                    display: flex;
                    gap: 8px;
                    align-items: center;
                    flex-wrap: wrap;
                }
            </style>
        </head>
        <body>
            <h1>🛡️ AI Surveillance Dashboard</h1>
            <p class="subtitle">Real-time YOLOv8 detection, object counts, target filter & alert log</p>

            <div class="grid">
                <div class="card video-card">
                    <div class="row" style="margin-bottom: 10px;">
                        <button class="start-btn" onclick="setCamera(true)">▶ Start Camera</button>
                        <button class="stop-btn" onclick="setCamera(false)">⏹ Stop Camera</button>
                        <span id="cam-status" class="muted">Status: Checking...</span>
                    </div>
                    <img id="cam-feed" src="/video_feed" width="720" height="480" alt="Live Camera Feed">
                </div>

                <div class="side-panel">
                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">🎯 Alert Target Filter</h3>
                        <div class="row">
                            <select id="target-select">
                                <option value="person">person</option>
                                <option value="cell phone">cell phone</option>
                                <option value="bottle">bottle</option>
                                <option value="cup">cup</option>
                                <option value="all">All Objects</option>
                            </select>
                            <button onclick="updateFilter()">Apply</button>
                        </div>
                        <div id="filter-status" class="muted">Active alert target: person</div>
                    </div>

                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">📊 Live Object Counts</h3>
                        <ul id="counts-list">
                            <li class="muted">Waiting for detections...</li>
                        </ul>
                    </div>

                    <div class="card">
                        <h3 style="margin-top: 0;">🚨 Alert Logs</h3>
                        <button onclick="takeSnapshot()">📸 Capture Snapshot</button>
                        <div id="snap-status" class="muted" style="margin-bottom: 8px;"></div>
                        <ul id="alerts-list">
                            <li class="muted">No alerts yet.</li>
                        </ul>
                    </div>
                </div>
            </div>

            <script>
                async function refreshStats() {
                    try {
                        const res = await fetch("/stats");
                        const data = await res.json();

                        const camStatusEl = document.getElementById("cam-status");
                        camStatusEl.textContent = data.camera_active ? "Status: Camera ON" : "Status: Camera OFF";

                        const countsEl = document.getElementById("counts-list");
                        const entries = Object.entries(data.counts || {});
                        if (!data.camera_active) {
                            countsEl.innerHTML = '<li class="muted">Camera is stopped</li>';
                        } else if (entries.length === 0) {
                            countsEl.innerHTML = '<li class="muted">No objects in current frame</li>';
                        } else {
                            countsEl.innerHTML = entries
                                .map(([obj, qty]) => `<li><strong>${obj}</strong>: ${qty}</li>`)
                                .join("");
                        }

                        const alertsEl = document.getElementById("alerts-list");
                        if (!data.alerts || data.alerts.length === 0) {
                            alertsEl.innerHTML = '<li class="muted">No alerts yet.</li>';
                        } else {
                            alertsEl.innerHTML = data.alerts
                                .map(msg => `<li>${msg}</li>`)
                                .join("");
                        }
                    } catch (err) {
                        console.error("Stats fetch error:", err);
                    }
                }

                async function setCamera(active) {
                    const endpoint = active ? "/camera/start" : "/camera/stop";
                    try {
                        await fetch(endpoint, { method: "POST" });
                        const img = document.getElementById("cam-feed");
                        if (active) {
                            img.src = "/video_feed?t=" + new Date().getTime();
                        }
                        refreshStats();
                    } catch (err) {
                        console.error("Camera toggle error:", err);
                    }
                }

                async function updateFilter() {
                    const target = document.getElementById("target-select").value;
                    const statusEl = document.getElementById("filter-status");
                    try {
                        const res = await fetch("/filter", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ target })
                        });
                        const data = await res.json();
                        statusEl.textContent = `Active alert target: ${data.target}`;
                    } catch (err) {
                        statusEl.textContent = "Failed to update filter";
                    }
                }

                async function takeSnapshot() {
                    const statusEl = document.getElementById("snap-status");
                    try {
                        const res = await fetch("/snapshot", { method: "POST" });
                        const data = await res.json();
                        statusEl.textContent = data.message || "Snapshot saved";
                        refreshStats();
                    } catch (err) {
                        statusEl.textContent = "Failed to save snapshot";
                    }
                }

                setInterval(refreshStats, 1000);
                refreshStats();
            </script>
        </body>
    </html>
    """


@app.post("/camera/start")
async def start_camera():
    opened = open_camera()
    return JSONResponse(content={"camera_active": opened})


@app.post("/camera/stop")
async def stop_camera():
    close_camera()
    return JSONResponse(content={"camera_active": False})


@app.post("/filter")
async def set_filter(req: FilterRequest):
    global target_object
    target_object = req.target.strip().lower()
    return JSONResponse(content={"target": target_object})


@app.post("/snapshot")
async def capture_snapshot():
    if latest_frame is None:
        return JSONResponse(status_code=400, content={"message": "No frame available yet"})
    filename = save_snapshot(latest_frame, prefix="manual")
    return JSONResponse(content={"message": f"Saved {filename}"})


@app.get("/stats")
async def get_stats():
    return JSONResponse(
        content={
            "counts": latest_counts,
            "alerts": alerts,
            "camera_active": camera_active,
        }
    )


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )