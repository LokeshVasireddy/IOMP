
# Fixed FastAPI with working video streaming + CORRECTED ENDPOINTS
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from pydantic import BaseModel
import time
import serial
import json
import cv2
import threading
import math
import socket
import subprocess
import atexit
import uvicorn


# ============================== 
# Camera cleanup on exit
# ============================== 
atexit.register(lambda: subprocess.run(['sudo', 'systemctl', 'stop', 'nvargus-daemon'], 
                                       stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL))


def full_camera_reset():
    """Complete camera reset"""
    print("\n🔧 Resetting camera...")
    try:
        subprocess.run(['sudo', 'pkill', '-9', '-f', 'nvargus'], timeout=2)
        time.sleep(1)
        subprocess.run(['sudo', 'systemctl', 'stop', 'nvargus-daemon'], timeout=5)
        time.sleep(2)
        subprocess.run(['sudo', 'rm', '-f', '/tmp/argus_socket'], timeout=2)
        subprocess.run(['sudo', 'systemctl', 'start', 'nvargus-daemon'], timeout=5)
        time.sleep(3)
        print("✅ Camera reset complete\n")
    except:
        pass


full_camera_reset()


# ============================== 
# Rover Motor Control
# ============================== 
class Rover:
    def __init__(self, port="/dev/ttyACM1", baud=115200):
        self.left_speed = 0.0
        self.right_speed = 0.0

        self.ddsm_ser = serial.Serial()
        self.ddsm_ser.port = port
        self.ddsm_ser.baudrate = baud
        self.ddsm_ser.dtr = False
        self.ddsm_ser.rts = False
        self.ddsm_ser.open()
        time.sleep(0.5)
        self.ddsm_ser.reset_input_buffer()
        self.ddsm_ser.reset_output_buffer()
        self._send_stop_commands()

        self.wheel_diameter = 0.065
        self.wheel_base = 0.15
        self.encoder_ticks_per_rev = 360

        self.left_encoder = 0
        self.right_encoder = 0

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.target_distance = 0.3
        self.target_angle = 90

        self.is_moving = False
        self.movement_lock = threading.Lock()

        self.odom_thread = threading.Thread(target=self._read_odometry, daemon=True)
        self.odom_running = True
        self.odom_thread.start()

        print("✅ Rover initialized - motors stopped")

    def _send_stop_commands(self):
        stop_command_left = {"T": 10010, "id": 2, "cmd": 0, "act": 3}
        stop_command_right = {"T": 10010, "id": 1, "cmd": 0, "act": 3}

        for _ in range(3):
            self.ddsm_ser.write((json.dumps(stop_command_right) + '\n').encode())
            time.sleep(0.05)
            self.ddsm_ser.write((json.dumps(stop_command_left) + '\n').encode())
            time.sleep(0.05)

        print("🛑 Stop commands sent to motors")

    def _read_odometry(self):
        while self.odom_running:
            try:
                if self.ddsm_ser.in_waiting:
                    line = self.ddsm_ser.readline().decode('utf-8').strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if 'enc_l' in data:
                        self.left_encoder = data['enc_l']
                    if 'enc_r' in data:
                        self.right_encoder = data['enc_r']
            except json.JSONDecodeError:
                pass
            except:
                pass
            time.sleep(0.01)

    def set_motor_speeds(self, left, right):
        self.left_speed = left
        self.right_speed = right

        command_left = {"T": 10010, "id": 2, "cmd": -left, "act": 3}
        command_right = {"T": 10010, "id": 1, "cmd": right, "act": 3}

        self.ddsm_ser.write((json.dumps(command_right) + '\n').encode())
        time.sleep(0.01)
        self.ddsm_ser.write((json.dumps(command_left) + '\n').encode())
        time.sleep(0.01)

    def stop(self):
        self.set_motor_speeds(0, 0)
        print("🛑 Rover stopped")

    def move_distance(self, distance, speed=80):
        if self.is_moving:
            print("⚠️ Already moving, ignoring command")
            return

        self.is_moving = True
        print(f"🚀 Moving {distance:.2f}m at speed {speed}")

        wheel_circumference = math.pi * self.wheel_diameter
        rotations_needed = abs(distance) / wheel_circumference
        target_ticks = int(rotations_needed * self.encoder_ticks_per_rev)

        start_left = self.left_encoder
        start_right = self.right_encoder

        motor_speed = speed if distance > 0 else -speed
        self.set_motor_speeds(motor_speed, motor_speed)

        while True:
            left_ticks = abs(self.left_encoder - start_left)
            right_ticks = abs(self.right_encoder - start_right)
            avg_ticks = (left_ticks + right_ticks) / 2

            if avg_ticks >= target_ticks:
                break

            if avg_ticks > target_ticks * 2:
                print("⚠️ Movement timeout")
                break

            time.sleep(0.05)

        self.stop()

        actual_ticks = (abs(self.left_encoder - start_left) + abs(self.right_encoder - start_right)) / 2
        actual_distance = (actual_ticks / self.encoder_ticks_per_rev) * wheel_circumference
        print(f"✅ Moved {actual_distance:.2f}m (target: {abs(distance):.2f}m)")

        self.is_moving = False

    def turn_angle(self, angle_degrees, speed=15):
        if self.is_moving:
            print("⚠️ Already moving, ignoring command")
            return

        self.is_moving = True
        print(f"🔄 Turning {angle_degrees}° at speed {speed}")

        angle_radians = abs(math.radians(angle_degrees))
        arc_length = (self.wheel_base / 2) * angle_radians
        wheel_circumference = math.pi * self.wheel_diameter
        rotations_needed = arc_length / wheel_circumference
        target_ticks = int(rotations_needed * self.encoder_ticks_per_rev)

        start_left = self.left_encoder
        start_right = self.right_encoder

        if angle_degrees > 0:
            self.set_motor_speeds(speed, -speed)
        else:
            self.set_motor_speeds(-speed, speed)

        while True:
            left_ticks = abs(self.left_encoder - start_left)
            right_ticks = abs(self.right_encoder - start_right)
            avg_ticks = (left_ticks + right_ticks) / 2

            if avg_ticks >= target_ticks:
                break

            if avg_ticks > target_ticks * 2:
                print("⚠️ Turn timeout")
                break

            time.sleep(0.05)

        self.stop()

        actual_ticks = (abs(self.left_encoder - start_left) + abs(self.right_encoder - start_right)) / 2
        actual_arc = (actual_ticks / self.encoder_ticks_per_rev) * wheel_circumference
        actual_angle = math.degrees((actual_arc * 2) / self.wheel_base)
        print(f"✅ Turned {actual_angle:.1f}° (target: {abs(angle_degrees)}°)")

        self.is_moving = False

    def move_forward(self):
        threading.Thread(target=self.move_distance, args=(self.target_distance,), daemon=True).start()

    def move_backward(self):
        threading.Thread(target=self.move_distance, args=(-self.target_distance,), daemon=True).start()

    def turn_left(self):
        threading.Thread(target=self.turn_angle, args=(self.target_angle,), daemon=True).start()

    def turn_right(self):
        threading.Thread(target=self.turn_angle, args=(-self.target_angle,), daemon=True).start()

    def emergency_stop(self):
        self.is_moving = False
        self.stop()


# ============================== 
# Pydantic Models
# ============================== 
class CommandRequest(BaseModel):
    """Request model for rover commands"""
    command: str

    class Config:
        example = {"command": "forward"}


# ============================== 
# Video Stream Handler
# ============================== 
class VideoStream:
    def __init__(self):
        self.output_frame = None
        self.lock = threading.Lock()
        self.streaming = False
        self.capture_thread = None
        self.camera = None

    def start_stream(self):
        if self.streaming:
            return

        print("🎥 Starting low-latency camera stream...")
        self.streaming = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()

    def _capture_frames(self):
        print("📷 Initializing CSI camera with low latency settings...")

        # OPTIMIZED PIPELINE FOR LOW LATENCY
        gst_pipeline = (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, framerate=40/1 ! "
            "nvvidconv flip-method=2 ! "
            "video/x-raw, format=BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=BGR ! "
            "appsink drop=true max-buffers=1 emit-signals=true sync=false"
        )

        try:
            self.camera = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

            if not self.camera.isOpened():
                raise Exception("Camera not opened")

            # Set additional low-latency properties
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Warm up camera
            print("  └─ Warming up camera...")
            for i in range(30):
                ret, _ = self.camera.read()
                if not ret:
                    time.sleep(0.1)

            print("✅ CSI camera ready (low latency mode)")

        except Exception as e:
            print(f"❌ Camera failed: {e}")
            return

        frame_count = 0
        consecutive_failures = 0

        # FIXED: Remove frame rate limiting - always update with latest frame
        while self.streaming:
            ret, frame = self.camera.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    print(f"❌ Camera lost after {frame_count} frames")
                    break
                time.sleep(0.05)
                continue

            consecutive_failures = 0
            frame_count += 1

            # Always update with latest frame
            with self.lock:
                self.output_frame = frame.copy()

        if self.camera:
            self.camera.release()
        print(f"🛑 Camera stopped ({frame_count} frames)")

    def generate_frames(self):
        """Generate frames for MJPEG streaming"""
        while True:
            with self.lock:
                if self.output_frame is None:
                    time.sleep(0.01)
                    continue

                # Fast JPEG encoding
                ret, buffer = cv2.imencode('.jpg', self.output_frame, 
                                          [cv2.IMWRITE_JPEG_QUALITY, 60,
                                           cv2.IMWRITE_JPEG_OPTIMIZE, 0])

                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    def get_latest_frame(self):
        """Get single latest frame as JPEG bytes"""
        with self.lock:
            if self.output_frame is None:
                return None

            ret, buffer = cv2.imencode('.jpg', self.output_frame,
                                      [cv2.IMWRITE_JPEG_QUALITY, 60,
                                       cv2.IMWRITE_JPEG_OPTIMIZE, 0])
            if not ret:
                return None

            return buffer.tobytes()

    def stop_stream(self):
        self.streaming = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        if self.camera:
            self.camera.release()


def get_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return '127.0.0.1'


# ============================== 
# Initialize Rover & Video Stream
# ============================== 
rover = Rover()
video_stream = VideoStream()
video_stream.start_stream()

app = FastAPI(title="Rover Control API")


HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Rover Control - FastAPI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body {
            background: #121212;
            color: white;
            font-family: Arial;
            margin: 0;
            padding: 20px;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
        }
        .main-layout {
            display: flex;
            gap: 20px;
            align-items: flex-start;
            justify-content: center;
            margin-top: 30px;
        }
        .stream-container {
            background: #1e1e1e;
            padding: 20px;
            border-radius: 15px;
            flex-shrink: 0;
        }
        #video-stream {
            width: 800px;
            height: 600px;
            border-radius: 10px;
            border: 3px solid #333;
            background: #000;
            display: block;
            object-fit: contain;
        }
        .controls-container {
            background: #1e1e1e;
            padding: 30px;
            border-radius: 15px;
            min-width: 350px;
        }
        .controls-container h2 {
            margin-top: 0;
            text-align: center;
        }
        button {
            width: 120px;
            height: 60px;
            font-size: 18px;
            margin: 10px;
            border-radius: 10px;
            border: none;
            cursor: pointer;
            transition: 0.2s;
            font-weight: bold;
        }
        button:hover {
            transform: scale(1.1);
        }
        button:active {
            transform: scale(0.95);
        }
        .fwd { background-color: #4CAF50; color: white; }
        .bwd { background-color: #E53935; color: white; }
        .left { background-color: #1E88E5; color: white; }
        .right { background-color: #FB8C00; color: white; }
        .stop { background-color: #757575; color: white; }
        #command-status {
            margin-top: 20px;
            padding: 10px;
            background: #333;
            border-radius: 5px;
            font-family: monospace;
            text-align: center;
        }
        .button-row {
            text-align: center;
        }
        @media (max-width: 1200px) {
            .main-layout {
                flex-direction: column;
                align-items: center;
            }
            #video-stream {
                width: 100%;
                max-width: 800px;
                height: auto;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 Rover Control - FastAPI (CORRECTED)</h1>

        <div class="main-layout">
            <div class="stream-container">
                <h2>📹 CSI Camera (Low Latency)</h2>
                <img id="video-stream" src="/video_feed" alt="Loading...">
            </div>

            <div class="controls-container">
                <h2>🎮 Controls</h2>

                <div class="button-row">
                    <button class="fwd" onclick="cmd('forward')">
                        ⬆️ Forward<br><small>(30cm)</small>
                    </button>
                </div>

                <div class="button-row">
                    <button class="left" onclick="cmd('left')">
                        ⬅️ Left<br><small>(90°)</small>
                    </button>
                    <button class="stop" onclick="cmd('stop')">
                        ⛔ STOP
                    </button>
                    <button class="right" onclick="cmd('right')">
                        ➡️ Right<br><small>(90°)</small>
                    </button>
                </div>

                <div class="button-row">
                    <button class="bwd" onclick="cmd('backward')">
                        ⬇️ Backward<br><small>(30cm)</small>
                    </button>
                </div>

                <div id="command-status">Ready</div>
            </div>
        </div>
    </div>

    <script>
        let reconnectAttempts = 0;

        document.getElementById('video-stream').onerror = function() {
            reconnectAttempts++;
            console.log(`Stream error, reconnecting... (attempt ${reconnectAttempts})`);
            setTimeout(() => {
                this.src = `/video_feed?t=${Date.now()}`;
            }, 1000);
        };

        document.getElementById('video-stream').onload = function() {
            reconnectAttempts = 0;
        };

        function cmd(dir) {
            document.getElementById('command-status').textContent = dir;

            fetch('/move', {
                method: 'POST',
                headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                body: `direction=${dir}`
            }).catch(err => console.error('Command failed:', err));

            setTimeout(() => {
                document.getElementById('command-status').textContent = 'Ready';
            }, 1500);
        }

        // Keyboard controls
        document.addEventListener('keydown', function(e) {
            if (e.key === 'ArrowUp' || e.key === 'w') cmd('forward');
            if (e.key === 'ArrowDown' || e.key === 's') cmd('backward');
            if (e.key === 'ArrowLeft' || e.key === 'a') cmd('left');
            if (e.key === 'ArrowRight' || e.key === 'd') cmd('right');
            if (e.key === ' ') cmd('stop');
            e.preventDefault();
        });
    </script>
</body>
</html>
"""


# ============================== 
# API ENDPOINTS
# ============================== 

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve HTML control page"""
    return HTML_PAGE


@app.get("/video_feed")
def video_feed():
    """MJPEG stream endpoint for browser viewing"""
    return StreamingResponse(
        video_stream.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/frame")
def get_frame():
    """Get single latest frame as JPEG"""
    frame_bytes = video_stream.get_latest_frame()
    if frame_bytes is None:
        return {"error": "No frame available"}

    return Response(content=frame_bytes, media_type="image/jpeg")


@app.post("/move")
async def move(direction: str = Form(...)):
    """
    Control rover using Form data (used by HTML buttons)
    Valid directions: forward, backward, left, right, stop
    """
    direction = direction.lower()

    if direction == "forward":
        rover.move_forward()
        return {"status": "ok", "command": "forward"}
    elif direction == "backward":
        rover.move_backward()
        return {"status": "ok", "command": "backward"}
    elif direction == "left":
        rover.turn_left()
        return {"status": "ok", "command": "left"}
    elif direction == "right":
        rover.turn_right()
        return {"status": "ok", "command": "right"}
    elif direction == "stop":
        rover.emergency_stop()
        return {"status": "ok", "command": "stop"}
    else:
        raise HTTPException(status_code=400, detail=f"Invalid direction: {direction}")


@app.post("/control")
async def control_rover(cmd_request: CommandRequest):
    """
    Control rover using JSON (used by API clients like curl, Python requests)
    Valid commands: forward, backward, left, right, stop

    Example:
        curl -X POST http://192.168.1.105:8080/control \
             -H "Content-Type: application/json" \
             -d '{"command": "forward"}'
    """
    command = cmd_request.command.lower()

    if command == "forward":
        rover.move_forward()
        return {"status": "success", "command": "forward", "message": "Moving forward"}

    elif command == "backward":
        rover.move_backward()
        return {"status": "success", "command": "backward", "message": "Moving backward"}

    elif command == "left":
        rover.turn_left()
        return {"status": "success", "command": "left", "message": "Turning left"}

    elif command == "right":
        rover.turn_right()
        return {"status": "success", "command": "right", "message": "Turning right"}

    elif command == "stop":
        rover.emergency_stop()
        return {"status": "success", "command": "stop", "message": "Emergency stop executed"}

    else:
        raise HTTPException(status_code=400, detail=f"Invalid command: {command}")


@app.get("/status")
async def get_status():
    """Get rover status"""
    return {
        "is_moving": rover.is_moving,
        "target_distance": rover.target_distance,
        "target_angle": rover.target_angle,
        "left_encoder": rover.left_encoder,
        "right_encoder": rover.right_encoder
    }


if __name__ == "__main__":
    local_ip = get_ip()
    port = 8080

    try:
        print("=" * 70)
        print("🚗 ROVER CONTROL - FastAPI (CORRECTED)")
        print("=" * 70)
        print(f"🌐 Web UI: http://{local_ip}:{port}")
        print(f"📹 Camera: 1280x720@40fps (low latency)")
        print(f"🎮 Controls: Use HTML buttons or keyboard (arrow keys)")
        print(f"🔗 API Endpoints:")
        print(f"   - POST /control (JSON)")
        print(f"   - POST /move (Form data)")
        print(f"   - GET /status (Current status)")
        print(f"   - GET /frame (Single frame JPEG)")
        print("=" * 70)

        uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning", workers=1)

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
        rover.odom_running = False
        video_stream.stop_stream()
        rover.stop()
