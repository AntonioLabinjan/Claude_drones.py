"""
Drone PID Robotics Demo
Standard-library Python simulator: Tkinter + math only.

Run:
    python3 drone_pid_robotics_demo.py

Controls:
    Start/Pause: button or Space
    Reset: R
    Auto/Manual: M
    Manual flight: W/S collective thrust, A/D roll torque
    Click in the arena: set a temporary target
"""

from __future__ import annotations

import math
import random
import time
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import ttk


WORLD_W = 22.0
WORLD_H = 12.0
DT = 0.01
SUBSTEPS = 3
GRAVITY = 9.81
WAYPOINT_RADIUS = 0.45
MAX_ROLL = math.radians(42)

COLORS = {
    "bg": "#050711",
    "panel": "#0b1020",
    "panel2": "#111a2e",
    "grid": "#1b2d4a",
    "grid_soft": "#102036",
    "text": "#c8d7e8",
    "muted": "#6f86a3",
    "cyan": "#33d6ff",
    "orange": "#ffb84d",
    "green": "#47e38b",
    "red": "#ff5c7a",
    "purple": "#b58cff",
    "yellow": "#ffdf5d",
    "ground": "#17321d",
    "obstacle": "#2c2035",
}


@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    integral_limit: float = 5.0
    out_min: float = -float("inf")
    out_max: float = float("inf")
    integral: float = 0.0
    prev_error: float = 0.0
    first: bool = True

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.first = True

    def update(self, error: float, dt: float) -> float:
        self.integral += error * dt
        self.integral = clamp(self.integral, -self.integral_limit, self.integral_limit)

        derivative = 0.0 if self.first else (error - self.prev_error) / dt
        self.first = False
        self.prev_error = error

        value = self.kp * error + self.ki * self.integral + self.kd * derivative
        return clamp(value, self.out_min, self.out_max)


@dataclass
class Drone:
    x: float = 2.0
    y: float = 2.0
    vx: float = 0.0
    vy: float = 0.0
    theta: float = 0.0
    omega: float = 0.0
    mass: float = 1.0
    inertia: float = 0.025
    arm: float = 0.32
    drag_linear: float = 0.08
    drag_angular: float = 0.035
    max_thrust_per_rotor: float = 13.5
    thrust_l: float = 4.905
    thrust_r: float = 4.905
    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def hover_thrust_per_rotor(self) -> float:
        return self.mass * GRAVITY / 2.0

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def reset(self) -> None:
        self.x = 2.0
        self.y = 2.0
        self.vx = 0.0
        self.vy = 0.0
        self.theta = 0.0
        self.omega = 0.0
        self.thrust_l = self.hover_thrust_per_rotor
        self.thrust_r = self.hover_thrust_per_rotor
        self.trail.clear()

    def step(self, thrust_l: float, thrust_r: float, wind_fx: float, wind_fy: float) -> None:
        self.thrust_l = clamp(thrust_l, 0.0, self.max_thrust_per_rotor)
        self.thrust_r = clamp(thrust_r, 0.0, self.max_thrust_per_rotor)

        total_thrust = self.thrust_l + self.thrust_r
        torque = (self.thrust_r - self.thrust_l) * self.arm

        ax = (-total_thrust * math.sin(self.theta) + wind_fx - self.drag_linear * self.vx) / self.mass
        ay = (total_thrust * math.cos(self.theta) - self.mass * GRAVITY + wind_fy - self.drag_linear * self.vy) / self.mass
        alpha = (torque - self.drag_angular * self.omega) / self.inertia

        self.vx += ax * DT
        self.vy += ay * DT
        self.omega += alpha * DT
        self.x += self.vx * DT
        self.y += self.vy * DT
        self.theta += self.omega * DT

        if self.theta > MAX_ROLL:
            self.theta = MAX_ROLL
            self.omega *= -0.15
        elif self.theta < -MAX_ROLL:
            self.theta = -MAX_ROLL
            self.omega *= -0.15

        self.handle_world_bounds()
        self.trail.append((self.x, self.y))
        if len(self.trail) > 900:
            del self.trail[:120]

    def handle_world_bounds(self) -> None:
        bounce = 0.25
        if self.x < 0.25:
            self.x = 0.25
            self.vx = abs(self.vx) * bounce
        elif self.x > WORLD_W - 0.25:
            self.x = WORLD_W - 0.25
            self.vx = -abs(self.vx) * bounce

        if self.y < 0.2:
            self.y = 0.2
            self.vy = max(0.0, self.vy) * bounce
            self.vx *= 0.75
            self.omega *= 0.55
        elif self.y > WORLD_H - 0.25:
            self.y = WORLD_H - 0.25
            self.vy = -abs(self.vy) * bounce


@dataclass
class Obstacle:
    x: float
    y: float
    r: float


class WindModel:
    def __init__(self) -> None:
        self.enabled = True
        self.strength = 0.8
        self.t = 0.0
        self.gust_x = 0.0
        self.gust_y = 0.0
        self.next_gust = 3.0

    def reset(self) -> None:
        self.t = 0.0
        self.gust_x = 0.0
        self.gust_y = 0.0
        self.next_gust = 3.0

    def step(self) -> tuple[float, float]:
        if not self.enabled:
            return 0.0, 0.0

        self.t += DT
        if self.t > self.next_gust:
            self.gust_x = random.uniform(-5.5, 5.5)
            self.gust_y = random.uniform(-1.5, 2.0)
            self.next_gust = self.t + random.uniform(2.5, 6.0)

        self.gust_x *= 0.995
        self.gust_y *= 0.995

        fx = self.gust_x + 1.4 * math.sin(0.55 * self.t) + 0.45 * math.sin(1.70 * self.t)
        fy = self.gust_y + 0.55 * math.cos(0.35 * self.t)
        return fx * self.strength, fy * self.strength


class Autopilot:
    def __init__(self, drone: Drone) -> None:
        self.drone = drone
        self.pid_x = PID(0.88, 0.02, 0.62, integral_limit=6, out_min=-MAX_ROLL, out_max=MAX_ROLL)
        self.pid_y = PID(2.35, 0.18, 1.05, integral_limit=7, out_min=-7.0, out_max=8.5)
        self.pid_theta = PID(9.0, 0.10, 1.85, integral_limit=3, out_min=-8.5, out_max=8.5)

    def reset(self) -> None:
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_theta.reset()

    def compute(self, target_x: float, target_y: float, avoid_x: float, avoid_y: float) -> tuple[float, float, float]:
        dx = target_x - self.drone.x + avoid_x
        dy = target_y - self.drone.y + avoid_y

        theta_des = -self.pid_x.update(dx, DT)
        altitude_command = self.pid_y.update(dy, DT)
        collective = self.drone.mass * GRAVITY + altitude_command

        theta_error = theta_des - self.drone.theta
        diff = self.pid_theta.update(theta_error, DT)

        left = collective / 2.0 - diff / 2.0
        right = collective / 2.0 + diff / 2.0
        return left, right, theta_des


class ToolTip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _event=None) -> None:
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + 18
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            self.tip,
            text=self.text,
            justify="left",
            background="#10182a",
            foreground=COLORS["text"],
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=6,
            font=("TkDefaultFont", 9),
            wraplength=280,
        )
        label.pack()

    def hide(self, _event=None) -> None:
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class DroneDemoApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Drone PID Robotics Demo")
        self.root.geometry("1360x820")
        self.root.minsize(1100, 680)
        self.root.configure(bg=COLORS["bg"])

        self.drone = Drone()
        self.wind = WindModel()
        self.auto = Autopilot(self.drone)

        self.running = True
        self.manual = False
        self.show_sensors = tk.BooleanVar(value=True)
        self.show_trail = tk.BooleanVar(value=True)
        self.show_wind = tk.BooleanVar(value=True)
        self.show_vectors = tk.BooleanVar(value=True)
        self.avoid_enabled = tk.BooleanVar(value=True)

        self.avoid_gain = tk.DoubleVar(value=1.15)
        self.sensor_range = tk.DoubleVar(value=3.0)
        self.mass = tk.DoubleVar(value=1.0)
        self.drag = tk.DoubleVar(value=0.08)

        self.target_override: tuple[float, float] | None = None
        self.theta_des = 0.0
        self.last_wind_fx = 0.0
        self.last_wind_fy = 0.0
        self.wp_index = 0
        self.laps = 0
        self.sim_t = 0.0
        self.last_frame_time = time.perf_counter()
        self.fps = 0
        self.frame_counter = 0
        self.fps_timer = time.perf_counter()
        self.keys: set[str] = set()

        self.waypoints = [
            (2.4, 3.0), (5.6, 7.8), (10.4, 8.7), (15.4, 6.5),
            (19.2, 8.8), (18.2, 3.1), (13.2, 2.0), (8.5, 4.4), (4.0, 2.0),
        ]
        self.obstacles = [
            Obstacle(7.3, 5.2, 0.85),
            Obstacle(12.8, 6.6, 1.05),
            Obstacle(16.4, 4.3, 0.9),
            Obstacle(10.2, 2.7, 0.7),
        ]
        self.wind_particles = [
            [random.uniform(0, WORLD_W), random.uniform(0.5, WORLD_H - 0.5), random.random()]
            for _ in range(70)
        ]
        self.history = {
            "err_x": [],
            "err_y": [],
            "roll": [],
            "tl": [],
            "tr": [],
            "speed": [],
        }
        self.max_history = 260

        self.build_style()
        self.build_ui()
        self.bind_events()
        self.reset_sim(full=False)
        self.loop()

    def build_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Panel.TFrame", background=COLORS["panel"], relief="flat")
        style.configure("Title.TLabel", background=COLORS["panel"], foreground=COLORS["cyan"], font=("TkDefaultFont", 10, "bold"))
        style.configure("TLabel", background=COLORS["panel"], foreground=COLORS["text"], font=("TkDefaultFont", 9))
        style.configure("Muted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"], font=("TkDefaultFont", 8))
        style.configure("Value.TLabel", background=COLORS["panel"], foreground=COLORS["cyan"], font=("TkDefaultFont", 10, "bold"))
        style.configure("TButton", background=COLORS["panel2"], foreground=COLORS["text"], borderwidth=1, padding=6)
        style.map("TButton", background=[("active", "#1b2c4c")])
        style.configure("TCheckbutton", background=COLORS["panel"], foreground=COLORS["text"])
        style.map("TCheckbutton", background=[("active", COLORS["panel"])])

    def build_ui(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = tk.Frame(self.root, bg="#070b17", height=48)
        header.grid(row=0, column=0, columnspan=3, sticky="ew")
        header.grid_propagate(False)
        tk.Label(
            header,
            text="DRONE PID ROBOTICS DEMO",
            bg="#070b17",
            fg=COLORS["cyan"],
            font=("TkDefaultFont", 15, "bold"),
            padx=16,
        ).pack(side="left")
        self.header_status = tk.Label(
            header,
            text="AUTO | RUNNING",
            bg="#070b17",
            fg=COLORS["green"],
            font=("TkDefaultFont", 10, "bold"),
            padx=16,
        )
        self.header_status.pack(side="right")
        self.header_stats = tk.Label(
            header,
            text="",
            bg="#070b17",
            fg=COLORS["muted"],
            font=("TkDefaultFont", 10),
        )
        self.header_stats.pack(side="right")

        left = ttk.Frame(self.root, style="Panel.TFrame", width=270)
        left.grid(row=1, column=0, sticky="ns")
        left.grid_propagate(False)

        center = ttk.Frame(self.root)
        center.grid(row=1, column=1, sticky="nsew")
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)

        right = ttk.Frame(self.root, style="Panel.TFrame", width=280)
        right.grid(row=1, column=2, sticky="ns")
        right.grid_propagate(False)

        self.canvas = tk.Canvas(center, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.status_bar = tk.Label(
            self.root,
            text="Click arena to set a temporary target. Tune PID while it flies.",
            bg="#070b17",
            fg=COLORS["muted"],
            anchor="w",
            padx=12,
            height=1,
        )
        self.status_bar.grid(row=2, column=0, columnspan=3, sticky="ew")

        self.build_left_panel(left)
        self.build_right_panel(right)

    def build_left_panel(self, parent: ttk.Frame) -> None:
        self.section(parent, "Mission Control", 0)
        self.add_buttons(parent, 1)

        self.section(parent, "Autopilot PID", 2, "Cascaded controller: X error becomes target roll, Y error becomes collective thrust.")
        self.add_slider(parent, "Kp X", self.auto.pid_x, "kp", 0.0, 2.8, 0.01, 3, "How aggressively the drone tilts toward the target.")
        self.add_slider(parent, "Kd X", self.auto.pid_x, "kd", 0.0, 2.8, 0.01, 4, "Damping for horizontal motion. Too low oscillates; too high becomes lazy.")
        self.add_slider(parent, "Kp Y", self.auto.pid_y, "kp", 0.0, 5.5, 0.01, 5, "Altitude correction strength.")
        self.add_slider(parent, "Kd Y", self.auto.pid_y, "kd", 0.0, 3.5, 0.01, 6, "Vertical damping. Keeps the drone from bouncing like a caffeinated ping-pong ball.")
        self.add_slider(parent, "Kp Roll", self.auto.pid_theta, "kp", 0.0, 16.0, 0.05, 7, "How fast the drone reaches the requested roll angle.")
        self.add_slider(parent, "Kd Roll", self.auto.pid_theta, "kd", 0.0, 5.0, 0.01, 8, "Angular damping. Prevents roll overshoot.")

        self.section(parent, "Environment", 9)
        self.add_var_slider(parent, "Wind", self.wind, "strength", 0.0, 2.5, 0.01, 10, "External disturbance force. This is where controllers earn their lunch money.")
        self.add_var_slider(parent, "Avoid", self, "avoid_gain_proxy", 0.0, 3.0, 0.01, 11, "Repulsive force created from range sensor readings near obstacles.")
        self.add_var_slider(parent, "Range", self, "sensor_range_proxy", 1.0, 6.0, 0.05, 12, "Maximum range of simulated range beams.")
        self.add_var_slider(parent, "Mass", self, "mass_proxy", 0.55, 1.75, 0.01, 13, "Drone mass. Heavier drone needs more thrust and responds slower.")
        self.add_var_slider(parent, "Drag", self, "drag_proxy", 0.0, 0.35, 0.005, 14, "Linear air drag. Higher drag stabilizes motion but reduces responsiveness.")

        self.section(parent, "Display", 15)
        self.add_check(parent, "Range sensors", self.show_sensors, 16)
        self.add_check(parent, "Flight trail", self.show_trail, 17)
        self.add_check(parent, "Wind particles", self.show_wind, 18)
        self.add_check(parent, "Thrust vectors", self.show_vectors, 19)
        self.add_check(parent, "Obstacle avoidance", self.avoid_enabled, 20)

    def build_right_panel(self, parent: ttk.Frame) -> None:
        self.section(parent, "Live Telemetry", 0)
        self.telemetry_labels: dict[str, ttk.Label] = {}
        rows = [
            ("pos", "Position"), ("vel", "Velocity"), ("alt", "Altitude"), ("speed", "Speed"),
            ("roll", "Roll"), ("omega", "Angular vel"), ("thrust", "Rotor thrust"),
            ("target", "Target"), ("wp", "Waypoint"), ("wind", "Wind force"),
        ]
        for i, (key, label) in enumerate(rows, start=1):
            frame = tk.Frame(parent, bg=COLORS["panel"])
            frame.grid(row=i, column=0, sticky="ew", padx=12, pady=2)
            frame.columnconfigure(1, weight=1)
            tk.Label(frame, text=label, bg=COLORS["panel"], fg=COLORS["muted"], font=("TkDefaultFont", 8)).grid(row=0, column=0, sticky="w")
            val = ttk.Label(frame, text="--", style="Value.TLabel")
            val.grid(row=0, column=1, sticky="e")
            self.telemetry_labels[key] = val

        self.section(parent, "Mini Graphs", len(rows) + 1, "Error, thrust, and roll history. Watch oscillation when PID is poorly tuned.")
        self.graph_error = tk.Canvas(parent, width=238, height=78, bg="#07101f", highlightthickness=1, highlightbackground="#1b2d4a")
        self.graph_error.grid(row=len(rows) + 2, column=0, sticky="ew", padx=12, pady=(2, 8))
        self.graph_thrust = tk.Canvas(parent, width=238, height=78, bg="#07101f", highlightthickness=1, highlightbackground="#1b2d4a")
        self.graph_thrust.grid(row=len(rows) + 3, column=0, sticky="ew", padx=12, pady=(2, 8))
        self.graph_roll = tk.Canvas(parent, width=238, height=78, bg="#07101f", highlightthickness=1, highlightbackground="#1b2d4a")
        self.graph_roll.grid(row=len(rows) + 4, column=0, sticky="ew", padx=12, pady=(2, 8))

        self.section(parent, "Waypoint Stack", len(rows) + 5)
        self.wp_box = tk.Text(
            parent,
            width=26,
            height=10,
            bg="#07101f",
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            padx=8,
            pady=8,
            font=("TkFixedFont", 9),
        )
        self.wp_box.grid(row=len(rows) + 6, column=0, sticky="ew", padx=12, pady=4)
        self.wp_box.configure(state="disabled")

    def section(self, parent: ttk.Frame, title: str, row: int, tip: str | None = None) -> None:
        frame = tk.Frame(parent, bg=COLORS["panel"])
        frame.grid(row=row, column=0, sticky="ew", padx=12, pady=(12, 5))
        frame.columnconfigure(0, weight=1)
        label = ttk.Label(frame, text=title.upper(), style="Title.TLabel")
        label.grid(row=0, column=0, sticky="w")
        if tip:
            q = tk.Label(frame, text="?", bg=COLORS["panel2"], fg=COLORS["orange"], width=2, cursor="question_arrow")
            q.grid(row=0, column=1, sticky="e")
            ToolTip(q, tip)

    def add_buttons(self, parent: ttk.Frame, row: int) -> None:
        frame = tk.Frame(parent, bg=COLORS["panel"])
        frame.grid(row=row, column=0, sticky="ew", padx=12, pady=4)
        frame.columnconfigure((0, 1), weight=1)
        ttk.Button(frame, text="Start / Pause", command=self.toggle_running).grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=3)
        ttk.Button(frame, text="Reset", command=lambda: self.reset_sim(full=True)).grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=3)
        ttk.Button(frame, text="Auto / Manual", command=self.toggle_manual).grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=3)
        ttk.Button(frame, text="New Obstacles", command=self.randomize_obstacles).grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=3)

        hint = tk.Label(
            frame,
            text="Keys: Space pause, M manual, R reset, WASD manual flight",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("TkDefaultFont", 8),
            wraplength=235,
            justify="left",
        )
        hint.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def add_slider(self, parent: ttk.Frame, label: str, pid: PID, attr: str, low: float, high: float, step: float, row: int, tip: str) -> None:
        value = tk.DoubleVar(value=getattr(pid, attr))

        def on_change(raw: str) -> None:
            setattr(pid, attr, float(raw))
            value_label.configure(text=f"{float(raw):.2f}")

        self.slider_row(parent, label, value, low, high, step, row, on_change, tip)

    def add_var_slider(self, parent: ttk.Frame, label: str, obj, attr: str, low: float, high: float, step: float, row: int, tip: str) -> None:
        if attr == "avoid_gain_proxy":
            value = self.avoid_gain
        elif attr == "sensor_range_proxy":
            value = self.sensor_range
        elif attr == "mass_proxy":
            value = self.mass
        elif attr == "drag_proxy":
            value = self.drag
        else:
            value = tk.DoubleVar(value=getattr(obj, attr))

        def on_change(raw: str) -> None:
            val = float(raw)
            if attr == "avoid_gain_proxy":
                self.avoid_gain.set(val)
            elif attr == "sensor_range_proxy":
                self.sensor_range.set(val)
            elif attr == "mass_proxy":
                self.mass.set(val)
                self.drone.mass = val
            elif attr == "drag_proxy":
                self.drag.set(val)
                self.drone.drag_linear = val
            else:
                setattr(obj, attr, val)
            value_label.configure(text=f"{val:.2f}")

        value_label = self.slider_row(parent, label, value, low, high, step, row, on_change, tip)

    def slider_row(self, parent: ttk.Frame, label: str, value: tk.DoubleVar, low: float, high: float, step: float, row: int, on_change, tip: str) -> ttk.Label:
        frame = tk.Frame(parent, bg=COLORS["panel"])
        frame.grid(row=row, column=0, sticky="ew", padx=12, pady=2)
        frame.columnconfigure(1, weight=1)

        name = tk.Label(frame, text=label, bg=COLORS["panel"], fg=COLORS["muted"], width=8, anchor="w", font=("TkDefaultFont", 8))
        name.grid(row=0, column=0, sticky="w")
        ToolTip(name, tip)

        scale = tk.Scale(
            frame,
            from_=low,
            to=high,
            resolution=step,
            orient="horizontal",
            variable=value,
            command=on_change,
            showvalue=False,
            bg=COLORS["panel"],
            fg=COLORS["text"],
            troughcolor="#1b2d4a",
            activebackground=COLORS["cyan"],
            highlightthickness=0,
            bd=0,
            sliderlength=14,
        )
        scale.grid(row=0, column=1, sticky="ew", padx=5)
        value_label = ttk.Label(frame, text=f"{value.get():.2f}", style="Value.TLabel", width=5)
        value_label.grid(row=0, column=2, sticky="e")
        return value_label

    def add_check(self, parent: ttk.Frame, label: str, var: tk.BooleanVar, row: int) -> None:
        frame = tk.Frame(parent, bg=COLORS["panel"])
        frame.grid(row=row, column=0, sticky="ew", padx=12, pady=1)
        cb = ttk.Checkbutton(frame, text=label, variable=var)
        cb.pack(anchor="w")

    def bind_events(self) -> None:
        self.root.bind("<KeyPress>", self.on_key_down)
        self.root.bind("<KeyRelease>", self.on_key_up)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

    def on_key_down(self, event: tk.Event) -> None:
        key = event.keysym.lower()
        if key in {"w", "a", "s", "d"}:
            self.keys.add(key)
        elif key == "space":
            self.toggle_running()
        elif key == "m":
            self.toggle_manual()
        elif key == "r":
            self.reset_sim(full=True)
        elif key == "escape":
            self.manual = False
            self.target_override = None
            self.auto.reset()

    def on_key_up(self, event: tk.Event) -> None:
        self.keys.discard(event.keysym.lower())

    def on_canvas_click(self, event: tk.Event) -> None:
        x, y = self.screen_to_world(event.x, event.y)
        if y < 0.2:
            y = 0.2
        self.target_override = (clamp(x, 0.4, WORLD_W - 0.4), clamp(y, 0.4, WORLD_H - 0.4))
        self.auto.reset()
        self.manual = False
        self.set_status(f"Temporary target set to ({self.target_override[0]:.1f}, {self.target_override[1]:.1f})")

    def toggle_running(self) -> None:
        self.running = not self.running
        self.set_status("Simulation running" if self.running else "Simulation paused")

    def toggle_manual(self) -> None:
        self.manual = not self.manual
        self.target_override = None
        self.auto.reset()
        self.set_status("Manual mode: use WASD" if self.manual else "Autopilot enabled")

    def reset_sim(self, full: bool) -> None:
        self.drone.reset()
        self.wind.reset()
        self.auto.reset()
        self.wp_index = 0
        self.laps = 0
        self.sim_t = 0.0
        self.target_override = None
        self.theta_des = 0.0
        for values in self.history.values():
            values.clear()
        if full:
            self.set_status("Simulation reset")

    def randomize_obstacles(self) -> None:
        self.obstacles.clear()
        forbidden = self.waypoints + [(2.0, 2.0)]
        attempts = 0
        while len(self.obstacles) < 5 and attempts < 500:
            attempts += 1
            candidate = Obstacle(
                random.uniform(4.0, WORLD_W - 3.0),
                random.uniform(1.6, WORLD_H - 2.0),
                random.uniform(0.55, 1.10),
            )
            if all(math.hypot(candidate.x - x, candidate.y - y) > candidate.r + 1.2 for x, y in forbidden):
                if all(math.hypot(candidate.x - o.x, candidate.y - o.y) > candidate.r + o.r + 1.0 for o in self.obstacles):
                    self.obstacles.append(candidate)
        self.set_status("Obstacle field randomized")

    def loop(self) -> None:
        now = time.perf_counter()
        if now - self.fps_timer >= 1.0:
            self.fps = self.frame_counter
            self.frame_counter = 0
            self.fps_timer = now
        self.frame_counter += 1

        if self.running:
            for _ in range(SUBSTEPS):
                self.physics_step()

        self.draw()
        self.update_ui()
        self.root.after(16, self.loop)

    def physics_step(self) -> None:
        self.drone.mass = self.mass.get()
        self.drone.drag_linear = self.drag.get()

        wind_fx, wind_fy = self.wind.step()
        self.last_wind_fx = wind_fx
        self.last_wind_fy = wind_fy
        avoid_x, avoid_y = self.compute_avoidance()

        if self.manual:
            thrust_l, thrust_r = self.manual_control()
        else:
            tx, ty = self.current_target()
            thrust_l, thrust_r, self.theta_des = self.auto.compute(tx, ty, avoid_x, avoid_y)

        self.drone.step(thrust_l, thrust_r, wind_fx, wind_fy)
        self.resolve_obstacle_collisions()
        self.update_waypoint_logic()
        self.update_particles(wind_fx, wind_fy)
        self.sim_t += DT

        tx, ty = self.current_target()
        self.push_history("err_x", tx - self.drone.x)
        self.push_history("err_y", ty - self.drone.y)
        self.push_history("roll", math.degrees(self.drone.theta))
        self.push_history("tl", self.drone.thrust_l)
        self.push_history("tr", self.drone.thrust_r)
        self.push_history("speed", self.drone.speed)

    def manual_control(self) -> tuple[float, float]:
        base = self.drone.hover_thrust_per_rotor
        collective = 0.0
        diff = 0.0

        if "w" in self.keys:
            collective += 4.2
        if "s" in self.keys:
            collective -= 3.4
        if "a" in self.keys:
            diff -= 5.2
        if "d" in self.keys:
            diff += 5.2

        left = base + collective / 2.0 - diff / 2.0
        right = base + collective / 2.0 + diff / 2.0
        return left, right

    def current_target(self) -> tuple[float, float]:
        if self.target_override is not None:
            return self.target_override
        return self.waypoints[self.wp_index]

    def update_waypoint_logic(self) -> None:
        if self.manual:
            return
        tx, ty = self.current_target()
        if math.hypot(self.drone.x - tx, self.drone.y - ty) <= WAYPOINT_RADIUS:
            if self.target_override is not None:
                self.target_override = None
                self.auto.reset()
                self.set_status("Temporary target reached; returning to waypoint mission")
                return
            self.wp_index += 1
            if self.wp_index >= len(self.waypoints):
                self.wp_index = 0
                self.laps += 1
            self.auto.reset()

    def compute_avoidance(self) -> tuple[float, float]:
        if not self.avoid_enabled.get():
            return 0.0, 0.0

        radius = self.sensor_range.get()
        gain = self.avoid_gain.get()
        ax = 0.0
        ay = 0.0
        for obs in self.obstacles:
            dx = self.drone.x - obs.x
            dy = self.drone.y - obs.y
            dist = math.hypot(dx, dy)
            influence = radius + obs.r
            if 0.001 < dist < influence:
                strength = ((influence - dist) / influence) ** 2
                ax += gain * strength * dx / dist * 3.0
                ay += gain * strength * dy / dist * 2.0
        return ax, ay

    def resolve_obstacle_collisions(self) -> None:
        for obs in self.obstacles:
            dx = self.drone.x - obs.x
            dy = self.drone.y - obs.y
            dist = math.hypot(dx, dy)
            min_dist = obs.r + 0.22
            if 0.001 < dist < min_dist:
                nx = dx / dist
                ny = dy / dist
                self.drone.x = obs.x + nx * min_dist
                self.drone.y = obs.y + ny * min_dist
                vn = self.drone.vx * nx + self.drone.vy * ny
                if vn < 0.0:
                    self.drone.vx -= 1.65 * vn * nx
                    self.drone.vy -= 1.65 * vn * ny
                self.drone.omega *= 0.45

    def update_particles(self, wind_fx: float, wind_fy: float) -> None:
        if not self.show_wind.get():
            return
        for p in self.wind_particles:
            p[0] += wind_fx * 0.015
            p[1] += wind_fy * 0.010
            p[2] += 0.012
            if p[0] < 0 or p[0] > WORLD_W or p[1] < 0 or p[1] > WORLD_H or p[2] > 1.0:
                p[0] = random.uniform(0, WORLD_W)
                p[1] = random.uniform(0.8, WORLD_H - 0.6)
                p[2] = 0.0

    def push_history(self, key: str, value: float) -> None:
        values = self.history[key]
        values.append(value)
        if len(values) > self.max_history:
            del values[0]

    def draw(self) -> None:
        self.canvas.delete("all")
        self.draw_background()
        self.draw_wind_particles()
        self.draw_obstacles()
        self.draw_waypoints()
        self.draw_trail()
        self.draw_range_sensors()
        self.draw_target()
        self.draw_drone()
        self.draw_hud()
        self.draw_graphs()

    def draw_background(self) -> None:
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        self.canvas.create_rectangle(0, 0, w, h, fill=COLORS["bg"], outline="")

        for x in range(int(WORLD_W) + 1):
            sx, _ = self.world_to_screen(x, 0)
            color = COLORS["grid"] if x % 2 == 0 else COLORS["grid_soft"]
            self.canvas.create_line(sx, 0, sx, h, fill=color)
        for y in range(int(WORLD_H) + 1):
            _, sy = self.world_to_screen(0, y)
            color = COLORS["grid"] if y % 2 == 0 else COLORS["grid_soft"]
            self.canvas.create_line(0, sy, w, sy, fill=color)

        _, ground_y = self.world_to_screen(0, 0)
        self.canvas.create_rectangle(0, ground_y, w, h, fill=COLORS["ground"], outline="")
        self.canvas.create_line(0, ground_y, w, ground_y, fill=COLORS["green"], width=2)
        for x in [i * 1.2 for i in range(20)]:
            sx, sy = self.world_to_screen(x, -0.12)
            self.canvas.create_rectangle(sx, sy - 2, sx + self.scale() * 0.45, sy + 2, fill="#4b5f22", outline="")

    def draw_wind_particles(self) -> None:
        if not self.show_wind.get() or not self.wind.enabled or self.wind.strength <= 0.01:
            return
        for x, y, age in self.wind_particles:
            sx, sy = self.world_to_screen(x, y)
            alpha_color = COLORS["green"] if age < 0.5 else "#245a3c"
            self.canvas.create_oval(sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5, fill=alpha_color, outline="")

    def draw_obstacles(self) -> None:
        for obs in self.obstacles:
            sx, sy = self.world_to_screen(obs.x, obs.y)
            r = obs.r * self.scale()
            self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill=COLORS["obstacle"], outline=COLORS["purple"], width=2)
            self.canvas.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, fill=COLORS["purple"], outline="")

    def draw_waypoints(self) -> None:
        if len(self.waypoints) > 1:
            pts = []
            for wp in self.waypoints + [self.waypoints[0]]:
                pts.extend(self.world_to_screen(*wp))
            self.canvas.create_line(*pts, fill="#513b1e", dash=(5, 6), width=1)

        for i, (x, y) in enumerate(self.waypoints):
            sx, sy = self.world_to_screen(x, y)
            active = not self.manual and self.target_override is None and i == self.wp_index
            visited = i < self.wp_index and self.target_override is None
            color = COLORS["orange"] if active else (COLORS["green"] if visited else "#66512c")
            r = WAYPOINT_RADIUS * self.scale()
            self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, outline=color, width=2 if active else 1, dash=() if active else (3, 5))
            self.canvas.create_text(sx + 20, sy - 12, text=f"WP{i + 1}", fill=color, font=("TkDefaultFont", 8, "bold"))

    def draw_trail(self) -> None:
        if not self.show_trail.get() or len(self.drone.trail) < 2:
            return
        pts = []
        for x, y in self.drone.trail[-360:]:
            pts.extend(self.world_to_screen(x, y))
        self.canvas.create_line(*pts, fill="#1e86b8", width=2, smooth=True)

    def draw_range_sensors(self) -> None:
        if not self.show_sensors.get():
            return
        rays = self.sensor_rays()
        for angle, distance in rays:
            ex = self.drone.x + math.cos(angle) * distance
            ey = self.drone.y + math.sin(angle) * distance
            sx, sy = self.world_to_screen(self.drone.x, self.drone.y)
            tx, ty = self.world_to_screen(ex, ey)
            hit = distance < self.sensor_range.get() * 0.98
            color = COLORS["red"] if hit else "#235879"
            self.canvas.create_line(sx, sy, tx, ty, fill=color, width=1)

    def sensor_rays(self) -> list[tuple[float, float]]:
        base_angles = [i * 22.5 for i in range(16)]
        max_range = self.sensor_range.get()
        rays = []
        for deg in base_angles:
            angle = math.radians(deg)
            distance = self.ray_distance(angle, max_range)
            rays.append((angle, distance))
        return rays

    def ray_distance(self, angle: float, max_range: float) -> float:
        ox, oy = self.drone.x, self.drone.y
        dx, dy = math.cos(angle), math.sin(angle)
        best = max_range

        if dx > 1e-6:
            best = min(best, (WORLD_W - ox) / dx)
        elif dx < -1e-6:
            best = min(best, (0.0 - ox) / dx)
        if dy > 1e-6:
            best = min(best, (WORLD_H - oy) / dy)
        elif dy < -1e-6:
            best = min(best, (0.0 - oy) / dy)

        for obs in self.obstacles:
            cx = ox - obs.x
            cy = oy - obs.y
            b = 2.0 * (cx * dx + cy * dy)
            c = cx * cx + cy * cy - obs.r * obs.r
            disc = b * b - 4.0 * c
            if disc < 0.0:
                continue
            root = math.sqrt(disc)
            t1 = (-b - root) / 2.0
            t2 = (-b + root) / 2.0
            for t in (t1, t2):
                if 0.0 < t < best:
                    best = t
        return clamp(best, 0.0, max_range)

    def draw_target(self) -> None:
        tx, ty = self.current_target()
        sx, sy = self.world_to_screen(tx, ty)
        color = COLORS["red"] if self.target_override else COLORS["orange"]
        self.canvas.create_line(sx - 13, sy, sx + 13, sy, fill=color, width=2)
        self.canvas.create_line(sx, sy - 13, sx, sy + 13, fill=color, width=2)
        self.canvas.create_oval(sx - 17, sy - 17, sx + 17, sy + 17, outline=color, width=1)

    def draw_drone(self) -> None:
        sx, sy = self.world_to_screen(self.drone.x, self.drone.y)
        scale = self.scale()
        theta = -self.drone.theta

        arm_px = self.drone.arm * scale
        body_w = 0.62 * scale
        body_h = 0.22 * scale

        left = rotate_point(-arm_px, 0, theta, sx, sy)
        right = rotate_point(arm_px, 0, theta, sx, sy)
        self.canvas.create_line(*left, *right, fill="#6d85c7", width=4)

        corners = [
            rotate_point(-body_w / 2, -body_h / 2, theta, sx, sy),
            rotate_point(body_w / 2, -body_h / 2, theta, sx, sy),
            rotate_point(body_w / 2, body_h / 2, theta, sx, sy),
            rotate_point(-body_w / 2, body_h / 2, theta, sx, sy),
        ]
        self.canvas.create_polygon(*flatten(corners), fill="#1a3978", outline=COLORS["cyan"], width=2)

        rotor_r = 0.18 * scale
        for point, thrust in ((left, self.drone.thrust_l), (right, self.drone.thrust_r)):
            px, py = point
            self.canvas.create_oval(px - rotor_r, py - rotor_r, px + rotor_r, py + rotor_r, outline=COLORS["cyan"], width=2)
            self.canvas.create_line(px - rotor_r, py, px + rotor_r, py, fill="#b7eaff", width=2)
            self.canvas.create_line(px, py - rotor_r * 0.55, px, py + rotor_r * 0.55, fill="#b7eaff", width=1)

            if self.show_vectors.get():
                vec_len = (thrust / self.drone.max_thrust_per_rotor) * 0.7 * scale
                ux = -math.sin(self.drone.theta)
                uy = -math.cos(self.drone.theta)
                self.canvas.create_line(px, py, px + ux * vec_len, py + uy * vec_len, fill=COLORS["orange"], width=3, arrow=tk.LAST)

        nose = rotate_point(body_w * 0.25, 0, theta, sx, sy)
        self.canvas.create_oval(nose[0] - 3, nose[1] - 3, nose[0] + 3, nose[1] + 3, fill=COLORS["cyan"], outline="")

    def draw_hud(self) -> None:
        w = self.canvas.winfo_width()
        self.canvas.create_rectangle(12, 12, 250, 84, fill="#07101f", outline="#1b2d4a")
        lines = [
            f"Mode: {'MANUAL' if self.manual else 'AUTO'}    FPS: {self.fps}",
            f"sim: {self.sim_t:6.2f}s   laps: {self.laps}",
            f"target roll: {math.degrees(self.theta_des):6.1f} deg",
        ]
        for i, text in enumerate(lines):
            self.canvas.create_text(24, 26 + i * 18, text=text, fill=COLORS["text"], anchor="w", font=("TkFixedFont", 9))

        hx, hy, r = w - 74, 75, 48
        self.canvas.create_oval(hx - r, hy - r, hx + r, hy + r, outline="#1b2d4a", width=2)
        horizon_y = hy
        angle = -self.drone.theta
        dx = math.cos(angle) * r
        dy = math.sin(angle) * r
        self.canvas.create_line(hx - dx, horizon_y + dy, hx + dx, horizon_y - dy, fill=COLORS["green"], width=2)
        self.canvas.create_line(hx - 12, hy, hx + 12, hy, fill=COLORS["cyan"], width=2)
        self.canvas.create_line(hx, hy - 12, hx, hy + 12, fill=COLORS["cyan"], width=1)
        self.canvas.create_text(hx, hy + r + 13, text="ATTITUDE", fill=COLORS["muted"], font=("TkDefaultFont", 8))

    def draw_graphs(self) -> None:
        self.draw_graph(self.graph_error, [self.history["err_x"], self.history["err_y"]], -5, 5, [COLORS["cyan"], COLORS["orange"]], "error x/y")
        self.draw_graph(self.graph_thrust, [self.history["tl"], self.history["tr"]], 0, self.drone.max_thrust_per_rotor, [COLORS["green"], COLORS["yellow"]], "thrust L/R")
        self.draw_graph(self.graph_roll, [self.history["roll"]], -45, 45, [COLORS["purple"]], "roll deg")

    def draw_graph(self, canvas: tk.Canvas, series: list[list[float]], ymin: float, ymax: float, colors: list[str], title: str) -> None:
        canvas.delete("all")
        w = max(1, canvas.winfo_width())
        h = max(1, canvas.winfo_height())
        canvas.create_rectangle(0, 0, w, h, fill="#07101f", outline="")
        canvas.create_text(8, 8, text=title, fill=COLORS["muted"], anchor="nw", font=("TkDefaultFont", 8))
        if ymin < 0 < ymax:
            y0 = h - (0 - ymin) / (ymax - ymin) * h
            canvas.create_line(0, y0, w, y0, fill="#20314e")
        for values, color in zip(series, colors):
            if len(values) < 2:
                continue
            points = []
            n = len(values)
            for i, val in enumerate(values):
                x = i / max(1, n - 1) * w
                y = h - (clamp(val, ymin, ymax) - ymin) / (ymax - ymin) * h
                points.extend((x, y))
            canvas.create_line(*points, fill=color, width=2)

    def update_ui(self) -> None:
        d = self.drone
        target = self.current_target()
        wind_fx, wind_fy = self.last_wind_fx, self.last_wind_fy
        self.telemetry_labels["pos"].configure(text=f"{d.x:5.2f}, {d.y:5.2f} m")
        self.telemetry_labels["vel"].configure(text=f"{d.vx:5.2f}, {d.vy:5.2f} m/s")
        self.telemetry_labels["alt"].configure(text=f"{d.y:5.2f} m")
        self.telemetry_labels["speed"].configure(text=f"{d.speed:5.2f} m/s")
        self.telemetry_labels["roll"].configure(text=f"{math.degrees(d.theta):6.2f} deg")
        self.telemetry_labels["omega"].configure(text=f"{d.omega:6.2f} rad/s")
        self.telemetry_labels["thrust"].configure(text=f"{d.thrust_l:4.1f} / {d.thrust_r:4.1f} N")
        self.telemetry_labels["target"].configure(text=f"{target[0]:4.1f}, {target[1]:4.1f} m")
        self.telemetry_labels["wp"].configure(text=f"{self.wp_index + 1}/{len(self.waypoints)} | laps {self.laps}")
        self.telemetry_labels["wind"].configure(text=f"{wind_fx:4.1f}, {wind_fy:4.1f} N")

        status = "MANUAL" if self.manual else "AUTO"
        run = "RUNNING" if self.running else "PAUSED"
        self.header_status.configure(text=f"{status} | {run}", fg=COLORS["orange"] if self.manual else COLORS["green"])
        self.header_stats.configure(text=f"t={self.sim_t:6.1f}s    pos=({d.x:4.1f}, {d.y:4.1f})    speed={d.speed:4.2f} m/s    wp={self.wp_index + 1}")

        self.wp_box.configure(state="normal")
        self.wp_box.delete("1.0", "end")
        for i, (x, y) in enumerate(self.waypoints):
            marker = ">" if i == self.wp_index and not self.manual and self.target_override is None else " "
            dist = math.hypot(d.x - x, d.y - y)
            self.wp_box.insert("end", f"{marker} WP{i + 1:02d}  ({x:4.1f},{y:4.1f})  {dist:4.1f}m\n")
        if self.target_override:
            self.wp_box.insert("end", f"\n> TMP  ({self.target_override[0]:4.1f},{self.target_override[1]:4.1f})\n")
        self.wp_box.configure(state="disabled")

    def set_status(self, text: str) -> None:
        self.status_bar.configure(text=text)

    def world_to_screen(self, x: float, y: float) -> tuple[float, float]:
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        pad = 28
        sx = pad + x / WORLD_W * (w - 2 * pad)
        sy = h - pad - y / WORLD_H * (h - 2 * pad)
        return sx, sy

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        pad = 28
        x = (sx - pad) / max(1, w - 2 * pad) * WORLD_W
        y = (h - pad - sy) / max(1, h - 2 * pad) * WORLD_H
        return x, y

    def scale(self) -> float:
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        return min((w - 56) / WORLD_W, (h - 56) / WORLD_H)

    def run(self) -> None:
        self.root.mainloop()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def rotate_point(x: float, y: float, angle: float, ox: float, oy: float) -> tuple[float, float]:
    ca = math.cos(angle)
    sa = math.sin(angle)
    return ox + x * ca - y * sa, oy + x * sa + y * ca


def flatten(points: list[tuple[float, float]]) -> list[float]:
    out = []
    for x, y in points:
        out.extend((x, y))
    return out


if __name__ == "__main__":
    DroneDemoApp().run()
