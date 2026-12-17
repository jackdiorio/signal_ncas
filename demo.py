"""
demo.py -- watch a trained signal NCA grow, and hurt it. Like the demo of
Growing NCAs, but the model runs here in Python and the browser only shows
the pictures.

    pip install flask
    python demo.py          then open http://127.0.0.1:5000

Two frames are shown: the picture the cells draw (left) and the signal of
every cell (right; white = its messages get through, dark = they are
removed). Click or drag on either frame to wipe a disc out of the cells, the
same damage the model was trained with, and watch how it responds.

The settings in the first block must match the ones the model was trained
with in sandbox.py.
"""

import base64
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request

import setup

# ----------------------------------------------------------------------
# Copy these from sandbox.py
# ----------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
TARGET_NAME = "image"
IMAGE_PATH = ROOT / "lizard-target.png"
BACKGROUND = (1.0, 1.0, 1.0)
GRID = 32
CHANNELS = 16
HIDDEN = 128
UPDATE_PROB = 0.5
SEED_SIGNAL = 0.98
# The three seed points: ((row, column) offset from the middle cell, colour).
# They must not lie on a line, and their colours must differ.
SEED_POINTS = [
    ((-3, 0), (1.0, 0.0, 0.0)),  # top: red
    ((2, -3), (0.0, 1.0, 0.0)),  # lower left: green
    ((2, 3), (0.0, 0.0, 1.0)),  # lower right: blue
]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------------
# What to run
# ----------------------------------------------------------------------

CHECKPOINT = ROOT / "signal_nca_out" / "model.pt"
PORT = 5000
START_SPEED = 30  # time steps per second (the page has a slider)

# ----------------------------------------------------------------------
# The model, and the state it is running
# ----------------------------------------------------------------------

GRAPH = setup.Graph(setup.make_lattice(GRID), GRID, DEVICE)
TARGET = setup.load_target(GRAPH, TARGET_NAME, IMAGE_PATH, BACKGROUND)
GRADED = TARGET.shape[-1]  # picture channels: 3 for colour, 1 for the smiley
MAKE_SEED = partial(setup.make_seed, GRAPH, CHANNELS, SEED_SIGNAL,
                    SEED_POINTS)

MODEL = setup.SignalNCA(CHANNELS, HIDDEN, UPDATE_PROB).to(DEVICE)
MODEL.load_state_dict(
    torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))

# The signal frame runs from dark blue (0) to white (1), like the figures.
SIGNAL_DARK = np.array([8, 48, 107], dtype=np.float32)
SIGNAL_LIGHT = np.array([247, 251, 255], dtype=np.float32)


class Simulation:
    """The state of the cells, advanced by a background thread. The web
    requests and the thread share it, so every access takes the lock.
    Nothing is trained here, so every method that touches the model runs
    without gradients (torch.no_grad)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.speed = START_SPEED
        self.reset()

    @torch.no_grad()
    def reset(self):
        """Back to the seed."""
        with self.lock:
            self.state = MAKE_SEED(1)
            self.steps = 0
            self.message_share = 1.0

    @torch.no_grad()
    def damage(self, row, col, radius):
        """Wipe a disc of cells out of the state."""
        row, col = row % GRID, col % GRID
        with self.lock:
            self.state = setup.damage(GRAPH, self.state, radius, radius,
                                      centre=(row, col))

    @torch.no_grad()
    def run_forever(self):
        """Advance the model, `speed` steps per second."""
        while True:
            if not self.running:
                time.sleep(0.05)
                continue
            started = time.time()
            with self.lock:
                self.state, used, possible = MODEL.step(GRAPH, self.state)
                self.steps += 1
                self.message_share = (used / possible.clamp(min=1)).item()
            time.sleep(max(0.0, 1 / self.speed - (time.time() - started)))

    @torch.no_grad()
    def frame(self):
        """Everything the page needs to draw: the two pictures as base64
        RGBA bytes, and a few numbers."""
        with self.lock:
            state = self.state.clone()
            steps, share = self.steps, self.message_share
        loss = setup.picture_loss(state, TARGET).item()

        picture = state[0, :, :GRADED].clamp(0, 1).cpu().numpy()
        if GRADED == 1:  # the smiley is grey
            picture = np.repeat(picture, 3, axis=1)
        signal = state[0, :, -1].clamp(0, 1).cpu().numpy()[:, None]
        signal_colour = (SIGNAL_DARK + signal * (SIGNAL_LIGHT - SIGNAL_DARK))
        return {
            "grid": GRID,
            "picture": encode_image(picture * 255),
            "signal": encode_image(signal_colour),
            "steps": steps,
            "loss": loss,
            "message_share": share,
            "mean_signal": float(signal.mean()),
            "running": self.running,
        }


def encode_image(colours):
    """(cells, 3) colours from 0 to 255 -> base64 of the RGBA bytes of a
    GRID x GRID image, which is what the page puts on a canvas."""
    rgb = colours.astype(np.uint8).reshape(GRID, GRID, 3)
    alpha = np.full((GRID, GRID, 1), 255, dtype=np.uint8)
    return base64.b64encode(np.concatenate([rgb, alpha], -1).tobytes()
                            ).decode()


SIM = Simulation()

# ----------------------------------------------------------------------
# The web page
# ----------------------------------------------------------------------

PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Signal NCA</title>
<style>
  body { font-family: sans-serif; background: #1b1b1f; color: #ddd;
         text-align: center; margin: 24px; }
  .frames { display: flex; justify-content: center; gap: 24px; }
  canvas { width: 384px; height: 384px; background: #000; cursor: crosshair;
           image-rendering: pixelated; touch-action: none; }
  .caption { margin: 6px 0; font-size: 14px; }
  #status { margin: 14px; font-family: monospace; }
  .controls { display: flex; justify-content: center; gap: 24px;
              align-items: center; }
  button { font-size: 15px; padding: 4px 14px; }
</style>
</head>
<body>
<h2>Signal NCA</h2>
<p>Click or drag on either frame to wipe out cells.</p>
<div class="frames">
  <div>
    <canvas id="picture"></canvas>
    <div class="caption">picture</div>
  </div>
  <div>
    <canvas id="signal"></canvas>
    <div class="caption">signal (white: messages get through, dark: removed)</div>
  </div>
</div>
<div id="status"></div>
<div class="controls">
  <button id="pause">pause</button>
  <button id="reset">reset to seed</button>
  <label>speed <input id="speed" type="range" min="1" max="120" value="__SPEED__">
    <span id="speedValue">__SPEED__</span> steps/s</label>
  <label>brush radius <input id="brush" type="range" min="1" max="10" value="3">
    <span id="brushValue">3</span> cells</label>
</div>

<script>
const pictureCanvas = document.getElementById("picture");
const signalCanvas = document.getElementById("signal");
let grid = 1;  // set by the first frame

// ---- Drawing ----------------------------------------------------------

// Put base64 RGBA bytes on a canvas that has one pixel per cell.
function draw(canvas, base64) {
  const bytes = Uint8ClampedArray.from(atob(base64), c => c.charCodeAt(0));
  canvas.width = grid;
  canvas.height = grid;
  canvas.getContext("2d").putImageData(new ImageData(bytes, grid, grid), 0, 0);
}

// Ask the server for the newest frame, draw it, and ask again.
async function refresh() {
  try {
    const frame = await (await fetch("/frame")).json();
    grid = frame.grid;
    draw(pictureCanvas, frame.picture);
    draw(signalCanvas, frame.signal);
    document.getElementById("status").textContent =
      `step ${frame.steps}   loss ${frame.loss.toFixed(4)}   ` +
      `mean signal ${frame.mean_signal.toFixed(2)}   ` +
      `messages used this step ${(100 * frame.message_share).toFixed(0)}%`;
    document.getElementById("pause").textContent =
      frame.running ? "pause" : "play";
  } catch (error) {
    document.getElementById("status").textContent = "no connection to the server";
  }
  setTimeout(refresh, 40);
}
refresh();

// ---- Damage: click or drag on either frame -----------------------------

let pressed = false;
let lastCell = null;

// Which cell is under the pointer? The canvas shows `grid` cells per side.
function cellAt(event, canvas) {
  const box = canvas.getBoundingClientRect();
  return {
    row: Math.floor((event.clientY - box.top) / box.height * grid),
    col: Math.floor((event.clientX - box.left) / box.width * grid),
  };
}

function wipe(event, canvas) {
  const cell = cellAt(event, canvas);
  if (lastCell && cell.row === lastCell.row && cell.col === lastCell.col) return;
  lastCell = cell;  // one request per cell, not per pixel of mouse movement
  post("/damage", {...cell, radius: Number(document.getElementById("brush").value)});
}

for (const canvas of [pictureCanvas, signalCanvas]) {
  canvas.addEventListener("pointerdown", event => {
    pressed = true; lastCell = null; wipe(event, canvas);
  });
  canvas.addEventListener("pointermove", event => { if (pressed) wipe(event, canvas); });
}
window.addEventListener("pointerup", () => { pressed = false; });

// ---- Controls ------------------------------------------------------------

function post(url, data) {
  return fetch(url, {method: "POST", headers: {"Content-Type": "application/json"},
                     body: JSON.stringify(data)});
}

document.getElementById("pause").onclick = () => post("/control", {toggle_pause: true});
document.getElementById("reset").onclick = () => post("/control", {reset: true});
document.getElementById("speed").oninput = event => {
  document.getElementById("speedValue").textContent = event.target.value;
  post("/control", {speed: Number(event.target.value)});
};
document.getElementById("brush").oninput = event => {
  document.getElementById("brushValue").textContent = event.target.value;
};
</script>
</body>
</html>
"""

# ----------------------------------------------------------------------
# The server
# ----------------------------------------------------------------------

app = Flask(__name__)


@app.route("/")
def page():
    return PAGE.replace("__SPEED__", str(START_SPEED))


@app.route("/frame")
def frame():
    return jsonify(SIM.frame())


@app.route("/damage", methods=["POST"])
def damage():
    data = request.get_json()
    SIM.damage(int(data["row"]), int(data["col"]), float(data["radius"]))
    return "", 204


@app.route("/control", methods=["POST"])
def control():
    data = request.get_json()
    if data.get("reset"):
        SIM.reset()
    if data.get("toggle_pause"):
        SIM.running = not SIM.running
    if "speed" in data:
        SIM.speed = max(1, int(data["speed"]))
    return "", 204


if __name__ == "__main__":
    threading.Thread(target=SIM.run_forever, daemon=True).start()
    print(f"open http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, threaded=True, use_reloader=False)
