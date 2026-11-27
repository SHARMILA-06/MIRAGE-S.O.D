from datetime import datetime
import time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import cv2
from ultralytics import YOLO

app = FastAPI(title="AI Surveillance & Object Tracking Dashboard")

# Fast testing-ku yolov8n.pt; accuracy-ku yolov8s.pt use pannalam
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

# Shared state for live counts & alerts
latest_counts = {}
alerts = []
last_person_alert_time = 0
ALERT_COOLDOWN_SECONDS = 5


def generate_frames():
    global latest_counts, alerts, last_person_alert_time

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()

        # Current frame object counts
        counts = {}
        for cls_id in results[0].boxes.cls:
            label = model.names[int(cls_id)]
            counts[label] = counts.get(label, 0) + 1

        latest_counts = counts

        # Person detect aana cooldown-oda alert log panrom
        now = time.time()
        if counts.get("person", 0) > 0 and (now - last_person_alert_time) >= ALERT_COOLDOWN_SECONDS:
            last_person_alert_time = now
            timestamp = datetime.now().strftime("%H:%M:%S")
            person_count = counts["person"]
            alerts.insert(0, f"[{timestamp}] 🚨 Person detected ({person_count})")
            alerts = alerts[:15]  # Keep latest 15 alerts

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
                }
                .side-panel {
                    width: 320px;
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
            </style>
        </head>
        <body>
            <h1>🛡️ AI Surveillance Dashboard</h1>
            <p class="subtitle">Real-time YOLOv8 detection, object counts & alert log</p>

            <div class="grid">
                <div class="card video-card">
                    <img src="/video_feed" width="720" height="480" alt="Live Camera Feed">
                </div>

                <div class="side-panel">
                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">📊 Live Object Counts</h3>
                        <ul id="counts-list">
                            <li class="muted">Waiting for detections...</li>
                        </ul>
                    </div>

                    <div class="card">
                        <h3 style="margin-top: 0;">🚨 Alert Logs</h3>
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

                        const countsEl = document.getElementById("counts-list");
                        const entries = Object.entries(data.counts || {});
                        if (entries.length === 0) {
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

                setInterval(refreshStats, 1000);
                refreshStats();
            </script>
        </body>
    </html>
    """


@app.get("/stats")
async def get_stats():
    return JSONResponse(content={"counts": latest_counts, "alerts": alerts})


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )