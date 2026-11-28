from datetime import datetime
import os
import time
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import cv2
from ultralytics import YOLO

app = FastAPI(title="AI Tactical & Small-Object Surveillance Dashboard")

MODEL_PATH = "yolov8n.pt"
model = YOLO(MODEL_PATH)

SNAPSHOT_DIR = "snapshots"
SAMPLE_DIR = "samples"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")

cap = None
camera_active = True
source_mode = "webcam"
video_path = None
source_version = 0

latest_counts = {}
alerts = []
last_alert_time = 0
ALERT_COOLDOWN_SECONDS = 5
target_object = "person"
latest_frame = None

conf_threshold = 0.25
img_size = 640
night_boost = False


class FilterRequest(BaseModel):
    target: str


class TuningRequest(BaseModel):
    conf: float
    imgsz: int
    night_boost: bool


def open_source():
    global cap, camera_active, source_mode, video_path, source_version
    if cap is not None:
        if cap.isOpened():
            cap.release()
        cap = None

    if source_mode == "video":
        if not video_path or not os.path.exists(video_path):
            camera_active = False
            source_version += 1
            return False
        cap = cv2.VideoCapture(video_path)
    else:
        source_mode = "webcam"
        cap = cv2.VideoCapture(0)

    camera_active = cap is not None and cap.isOpened()
    source_version += 1
    return camera_active


def close_source():
    global cap, camera_active, latest_frame, source_version
    camera_active = False
    latest_frame = None
    if cap is not None:
        if cap.isOpened():
            cap.release()
        cap = None
    source_version += 1


def enhance_low_light(frame):
    return cv2.convertScaleAbs(frame, alpha=1.35, beta=30)


def save_snapshot(frame, prefix="snap"):
    filename = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S.jpg")
    filepath = os.path.join(SNAPSHOT_DIR, filename)
    cv2.imwrite(filepath, frame)
    return filename


def get_recent_snapshots(limit=6):
    files = [
        f for f in os.listdir(SNAPSHOT_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(SNAPSHOT_DIR, x)), reverse=True)
    return files[:limit]


def generate_frames():
    global cap, camera_active, source_mode, video_path, source_version
    global latest_counts, alerts, last_alert_time, latest_frame
    global target_object, conf_threshold, img_size, night_boost

    local_version = -1

    while True:
        if not camera_active:
            time.sleep(0.2)
            continue

        if local_version != source_version or cap is None or not cap.isOpened():
            opened = open_source()
            local_version = source_version
            if not opened:
                time.sleep(0.2)
                continue

        success, frame = cap.read()
        if not success:
            if source_mode == "video" and cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            time.sleep(0.1)
            continue

        if night_boost:
            frame = enhance_low_light(frame)

        results = model(frame, conf=conf_threshold, imgsz=img_size, verbose=False)
        annotated_frame = results[0].plot()
        latest_frame = annotated_frame.copy()

        counts = {}
        for cls_id in results[0].boxes.cls:
            label = model.names[int(cls_id)]
            counts[label] = counts.get(label, 0) + 1

        latest_counts = counts

        current_filter = target_object.lower()
        triggered_label = None
        triggered_count = 0

        if current_filter == "all" and len(counts) > 0:
            triggered_label, triggered_count = next(iter(counts.items()))
        elif current_filter != "all" and counts.get(current_filter, 0) > 0:
            triggered_label = current_filter
            triggered_count = counts[current_filter]

        now = time.time()
        if triggered_label is not None and (now - last_alert_time) >= ALERT_COOLDOWN_SECONDS:
            last_alert_time = now
            timestamp = datetime.now().strftime("%H:%M:%S")
            snap_name = save_snapshot(annotated_frame, prefix=triggered_label.replace(" ", "_"))
            severity = "HIGH" if current_filter != "all" or triggered_label in ("person", "backpack", "cell phone") else "INFO"
            alerts.insert(
                0,
                {
                    "text": f"[{timestamp}] {triggered_label} detected ({triggered_count}) — saved {snap_name}",
                    "severity": severity,
                },
            )
            alerts = alerts[:15]

        ret, buffer = cv2.imencode(".jpg", annotated_frame)
        if not ret:
            continue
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
            <title>AI Tactical Surveillance Dashboard</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background-color: #0b1120;
                    color: #f8fafc;
                    margin: 0;
                    padding: 20px;
                }
                h1 { margin-bottom: 4px; }
                .subtitle { color: #94a3b8; margin-top: 0; font-size: 14px; }
                .grid {
                    display: flex;
                    gap: 20px;
                    flex-wrap: wrap;
                    align-items: flex-start;
                    margin-top: 16px;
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
                    width: 360px;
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
                    font-size: 13px;
                }
                li.high-alert {
                    background: #3b0d14;
                    border-color: #ef4444;
                    color: #fecaca;
                }
                .badge-high {
                    display: inline-block;
                    background: #dc2626;
                    color: #ffffff;
                    font-size: 11px;
                    font-weight: bold;
                    padding: 2px 6px;
                    border-radius: 4px;
                    margin-right: 6px;
                }
                .badge-info {
                    display: inline-block;
                    background: #0284c7;
                    color: #ffffff;
                    font-size: 11px;
                    font-weight: bold;
                    padding: 2px 6px;
                    border-radius: 4px;
                    margin-right: 6px;
                }
                .muted { color: #94a3b8; font-size: 13px; }
                button, select, input[type="file"] {
                    padding: 7px 10px;
                    border-radius: 6px;
                    font-size: 13px;
                    margin-bottom: 6px;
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
                button.start-btn { background: #16a34a; }
                .row {
                    display: flex;
                    gap: 8px;
                    align-items: center;
                    flex-wrap: wrap;
                }
                .gallery {
                    display: grid;
                    grid-template-columns: repeat(3, 1fr);
                    gap: 8px;
                    margin-top: 10px;
                }
                .gallery img {
                    width: 100%;
                    border-radius: 6px;
                    border: 1px solid #475569;
                }
            </style>
        </head>
        <body>
            <h1>🛡️ AI Small-Object & Tactical Surveillance Dashboard</h1>
            <p class="subtitle">Real-time YOLOv8 detection, low-light enhancement, small-object tuning & thermal/video testing</p>

            <div class="grid">
                <div>
                    <div class="card video-card" style="margin-bottom: 16px;">
                        <div class="row" style="margin-bottom: 10px;">
                            <button class="start-btn" onclick="setCamera(true)">▶ Start</button>
                            <button class="stop-btn" onclick="setCamera(false)">⏹ Stop</button>
                            <button onclick="switchWebcam()">📷 Live Webcam</button>
                            <button onclick="toggleSound()" id="sound-btn">🔔 Alert Sound: ON</button>
                            <span id="cam-status" class="muted">Status: Checking...</span>
                        </div>
                        <img id="cam-feed" src="/video_feed" width="720" height="480" alt="Live Feed">
                    </div>

                    <div class="card">
                        <h3 style="margin-top: 0;">🎞️ Thermal / Night-Vision Sample Video Test</h3>
                        <p class="muted" style="margin-top: 0;">Upload any thermal, IR, or night surveillance .mp4 video to test detection without hardware:</p>
                        <div class="row">
                            <input type="file" id="video-file" accept="video/*">
                            <button onclick="uploadVideo()">Upload & Run Video</button>
                        </div>
                        <div id="video-status" class="muted"></div>
                    </div>
                </div>

                <div class="side-panel">
                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">🔬 Small-Object & Night Tuning</h3>
                        <label class="muted">Confidence Threshold: <strong id="conf-val">0.25</strong></label><br>
                        <input type="range" id="conf-slider" min="0.10" max="0.75" step="0.05" value="0.25" style="width: 100%;"
                               oninput="document.getElementById('conf-val').textContent = this.value">

                        <div class="row" style="margin-top: 8px;">
                            <label class="muted">Resolution:</label>
                            <select id="imgsz-select">
                                <option value="640" selected>640 (Balanced)</option>
                                <option value="960">960 (Small Objects)</option>
                            </select>
                            <label class="muted">
                                <input type="checkbox" id="night-check"> Night Boost
                            </label>
                        </div>
                        <button onclick="applyTuning()" style="margin-top: 6px;">Apply Tuning</button>
                        <div id="tuning-status" class="muted"></div>
                    </div>

                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">🎯 Threat / Target Filter</h3>
                        <div class="row">
                            <select id="target-select">
                                <option value="person">person</option>
                                <option value="cell phone">cell phone (small obj test)</option>
                                <option value="bottle">bottle</option>
                                <option value="backpack">backpack (suspicious bag)</option>
                                <option value="all">All Objects</option>
                            </select>
                            <button onclick="updateFilter()">Apply</button>
                        </div>
                        <div id="filter-status" class="muted">Active target: person</div>
                    </div>

                    <div class="card" style="margin-bottom: 16px;">
                        <h3 style="margin-top: 0;">📊 Live Object Counts</h3>
                        <ul id="counts-list">
                            <li class="muted">Waiting for detections...</li>
                        </ul>
                    </div>

                    <div class="card">
                        <h3 style="margin-top: 0;">🚨 Alert Logs & Evidence</h3>
                        <button onclick="takeSnapshot()">📸 Manual Snapshot</button>
                        <div id="snap-status" class="muted" style="margin-bottom: 8px;"></div>
                        <ul id="alerts-list">
                            <li class="muted">No alerts yet.</li>
                        </ul>
                        <div class="gallery" id="snap-gallery"></div>
                    </div>
                </div>
            </div>

            <script>
                let soundEnabled = true;
                let lastAlertKey = "";

                function toggleSound() {
                    soundEnabled = !soundEnabled;
                    document.getElementById("sound-btn").textContent = soundEnabled
                        ? "🔔 Alert Sound: ON"
                        : "🔕 Alert Sound: OFF";
                }

                function playBeep() {
                    if (!soundEnabled) return;
                    try {
                        const ctx = new (window.AudioContext || window.webkitAudioContext)();
                        const osc = ctx.createOscillator();
                        const gain = ctx.createGain();
                        osc.type = "sine";
                        osc.frequency.setValueAtTime(880, ctx.currentTime);
                        gain.gain.setValueAtTime(0.15, ctx.currentTime);
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        osc.start();
                        osc.stop(ctx.currentTime + 0.18);
                    } catch (e) {}
                }

                async function refreshStats() {
                    try {
                        const res = await fetch("/stats");
                        const data = await res.json();

                        document.getElementById("cam-status").textContent =
                            data.camera_active ? `Mode: ${data.source_mode.toUpperCase()} (ON)` : "Status: OFF";

                        const countsEl = document.getElementById("counts-list");
                        const entries = Object.entries(data.counts || {});
                        if (!data.camera_active) {
                            countsEl.innerHTML = '<li class="muted">Feed stopped</li>';
                        } else if (entries.length === 0) {
                            countsEl.innerHTML = '<li class="muted">No objects detected</li>';
                        } else {
                            countsEl.innerHTML = entries
                                .map(([obj, qty]) => `<li><strong>${obj}</strong>: ${qty}</li>`)
                                .join("");
                        }

                        const alertsEl = document.getElementById("alerts-list");
                        if (!data.alerts || data.alerts.length === 0) {
                            alertsEl.innerHTML = '<li class="muted">No alerts yet.</li>';
                        } else {
                            const topItem = data.alerts[0];
                            const topKey = typeof topItem === "string" ? topItem : topItem.text;
                            if (topKey !== lastAlertKey) {
                                lastAlertKey = topKey;
                                playBeep();
                            }
                            alertsEl.innerHTML = data.alerts
                                .map(item => {
                                    const text = typeof item === "string" ? item : item.text;
                                    const sev = typeof item === "string" ? "HIGH" : (item.severity || "HIGH");
                                    const isHigh = sev === "HIGH";
                                    const badge = isHigh
                                        ? '<span class="badge-high">HIGH ALERT</span>'
                                        : '<span class="badge-info">INFO</span>';
                                    return `<li class="${isHigh ? "high-alert" : ""}">${badge}${text}</li>`;
                                })
                                .join("");
                        }

                        const galleryEl = document.getElementById("snap-gallery");
                        if (data.snapshots && data.snapshots.length > 0) {
                            galleryEl.innerHTML = data.snapshots
                                .map(file => `<a href="/snapshots/${file}" target="_blank"><img src="/snapshots/${file}" title="${file}"></a>`)
                                .join("");
                        }
                    } catch (err) {
                        console.error(err);
                    }
                }

                async function setCamera(active) {
                    const endpoint = active ? "/camera/start" : "/camera/stop";
                    await fetch(endpoint, { method: "POST" });
                    if (active) {
                        document.getElementById("cam-feed").src = "/video_feed?t=" + new Date().getTime();
                    }
                    refreshStats();
                }

                async function switchWebcam() {
                    await fetch("/source/webcam", { method: "POST" });
                    document.getElementById("cam-feed").src = "/video_feed?t=" + new Date().getTime();
                    document.getElementById("video-status").textContent = "Switched to Live Webcam";
                    refreshStats();
                }

                async function uploadVideo() {
                    const fileInput = document.getElementById("video-file");
                    const statusEl = document.getElementById("video-status");
                    if (!fileInput.files.length) {
                        statusEl.textContent = "Please choose a video file first.";
                        return;
                    }

                    const formData = new FormData();
                    formData.append("file", fileInput.files[0]);
                    statusEl.textContent = "Uploading and switching feed...";

                    try {
                        const res = await fetch("/source/video", {
                            method: "POST",
                            body: formData
                        });
                        const data = await res.json();
                        if (!res.ok) {
                            statusEl.textContent = `Upload failed (${res.status}): ${data.detail || data.message || "Error"}`;
                            return;
                        }
                        statusEl.textContent = data.message || "Running video feed";
                        const img = document.getElementById("cam-feed");
                        img.src = "";
                        setTimeout(() => {
                            img.src = "/video_feed?t=" + new Date().getTime();
                        }, 150);
                        refreshStats();
                    } catch (err) {
                        statusEl.textContent = `Error: ${err.message}`;
                    }
                }

                async function applyTuning() {
                    const conf = parseFloat(document.getElementById("conf-slider").value);
                    const imgsz = parseInt(document.getElementById("imgsz-select").value);
                    const night_boost = document.getElementById("night-check").checked;

                    const res = await fetch("/tuning", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ conf, imgsz, night_boost })
                    });
                    const data = await res.json();
                    document.getElementById("tuning-status").textContent =
                        `Applied: conf=${data.conf}, imgsz=${data.imgsz}, night=${data.night_boost}`;
                }

                async function updateFilter() {
                    const target = document.getElementById("target-select").value;
                    const res = await fetch("/filter", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ target })
                    });
                    const data = await res.json();
                    document.getElementById("filter-status").textContent = `Active target: ${data.target}`;
                }

                async function takeSnapshot() {
                    const res = await fetch("/snapshot", { method: "POST" });
                    const data = await res.json();
                    document.getElementById("snap-status").textContent = data.message || "Snapshot saved";
                    refreshStats();
                }

                setInterval(refreshStats, 1000);
                refreshStats();
            </script>
        </body>
    </html>
    """


@app.post("/camera/start")
async def start_camera():
    return JSONResponse(content={"camera_active": open_source()})


@app.post("/camera/stop")
async def stop_camera():
    close_source()
    return JSONResponse(content={"camera_active": False})


@app.post("/source/webcam")
async def use_webcam():
    global source_mode
    source_mode = "webcam"
    return JSONResponse(content={"camera_active": open_source(), "source_mode": source_mode})


@app.post("/source/video")
async def upload_and_use_video(file: UploadFile = File(...)):
    global source_mode, video_path
    save_path = os.path.join(SAMPLE_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())
    video_path = save_path
    source_mode = "video"
    opened = open_source()
    return JSONResponse(content={"camera_active": opened, "message": f"Running sample: {file.filename}"})


@app.post("/tuning")
async def update_tuning(req: TuningRequest):
    global conf_threshold, img_size, night_boost
    conf_threshold = req.conf
    img_size = req.imgsz
    night_boost = req.night_boost
    return JSONResponse(content={"conf": conf_threshold, "imgsz": img_size, "night_boost": night_boost})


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
            "source_mode": source_mode,
            "snapshots": get_recent_snapshots(),
        }
    )


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )