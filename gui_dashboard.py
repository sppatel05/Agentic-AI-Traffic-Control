"""
gui_dashboard.py
Interactive GUI Dashboard for Indian AI Traffic Control System
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
from typing import Optional
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from config import SimulationConfig
from coordinator import TrafficCoordinator
from models import SignalPhase


class TrafficControlGUI:
    """
    Real-time GUI dashboard for traffic simulation and route guidance
    """
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("🚦 Indian AI Traffic Control System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1e1e1e')
        
        # Simulation components
        self.config = SimulationConfig()
        self.config.total_steps = 5000  # Long simulation
        self.coordinator: Optional[TrafficCoordinator] = None
        self.simulation_running = False
        self.simulation_thread: Optional[threading.Thread] = None
        
        # GUI state
        self.selected_origin = None
        self.selected_destination = None
        self.current_routes = []
        
        # Metrics tracking
        self.speed_history = []
        self.congestion_history = []
        self.queue_history = []
        self.step_history = []
        
        self._build_ui()
        
    def _build_ui(self):
        """Build the complete UI"""
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel: Controls and info
        left_panel = tk.Frame(main_frame, bg='#2d2d2d', width=350)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right panel: Visualization
        right_panel = tk.Frame(main_frame, bg='#2d2d2d')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Build sections
        self._build_control_panel(left_panel)
        self._build_route_panel(left_panel)
        self._build_stats_panel(left_panel)
        self._build_visualization_panel(right_panel)
        
    def _build_control_panel(self, parent):
        """Build simulation control panel"""
        
        frame = tk.LabelFrame(
            parent, text="🎮 Simulation Control",
            bg='#2d2d2d', fg='white', font=('Arial', 12, 'bold')
        )
        frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Mode selection
        mode_frame = tk.Frame(frame, bg='#2d2d2d')
        mode_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            mode_frame, text="Mode:", bg='#2d2d2d', fg='white'
        ).pack(side=tk.LEFT)
        
        self.mode_var = tk.StringVar(value="AI")
        tk.Radiobutton(
            mode_frame, text="AI Learning", variable=self.mode_var,
            value="AI", bg='#2d2d2d', fg='white', selectcolor='#1e1e1e'
        ).pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(
            mode_frame, text="Fixed-Time", variable=self.mode_var,
            value="Fixed", bg='#2d2d2d', fg='white', selectcolor='#1e1e1e'
        ).pack(side=tk.LEFT)
        
        # Control buttons
        btn_frame = tk.Frame(frame, bg='#2d2d2d')
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.start_btn = tk.Button(
            btn_frame, text="▶ Start", command=self.start_simulation,
            bg='#4CAF50', fg='white', font=('Arial', 10, 'bold'),
            width=10, cursor='hand2'
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(
            btn_frame, text="⏸ Stop", command=self.stop_simulation,
            bg='#f44336', fg='white', font=('Arial', 10, 'bold'),
            width=10, state=tk.DISABLED, cursor='hand2'
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.reset_btn = tk.Button(
            btn_frame, text="🔄 Reset", command=self.reset_simulation,
            bg='#2196F3', fg='white', font=('Arial', 10, 'bold'),
            width=10, cursor='hand2'
        )
        self.reset_btn.pack(side=tk.LEFT, padx=5)
        
        # Simulation speed
        speed_frame = tk.Frame(frame, bg='#2d2d2d')
        speed_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            speed_frame, text="Speed:", bg='#2d2d2d', fg='white'
        ).pack(side=tk.LEFT)
        
        self.speed_scale = tk.Scale(
            speed_frame, from_=1, to=100, orient=tk.HORIZONTAL,
            bg='#2d2d2d', fg='white', highlightthickness=0
        )
        self.speed_scale.set(50)
        self.speed_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
    def _build_route_panel(self, parent):
        """Build route guidance panel"""
        
        frame = tk.LabelFrame(
            parent, text="🗺️ Route Guidance",
            bg='#2d2d2d', fg='white', font=('Arial', 12, 'bold')
        )
        frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Origin selection
        origin_frame = tk.Frame(frame, bg='#2d2d2d')
        origin_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            origin_frame, text="Origin:", bg='#2d2d2d', fg='white', width=10
        ).pack(side=tk.LEFT)
        
        self.origin_entry = tk.Entry(origin_frame, width=15)
        self.origin_entry.pack(side=tk.LEFT, padx=5)
        self.origin_entry.insert(0, "0,0")
        
        # Destination selection
        dest_frame = tk.Frame(frame, bg='#2d2d2d')
        dest_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Label(
            dest_frame, text="Destination:", bg='#2d2d2d', fg='white', width=10
        ).pack(side=tk.LEFT)
        
        self.dest_entry = tk.Entry(dest_frame, width=15)
        self.dest_entry.pack(side=tk.LEFT, padx=5)
        self.dest_entry.insert(0, "3,3")
        
        # Find routes button
        tk.Button(
            frame, text="🔍 Find Routes", command=self.find_routes,
            bg='#FF9800', fg='white', font=('Arial', 10, 'bold'),
            cursor='hand2'
        ).pack(pady=10)
        
        # Routes display
        self.routes_text = tk.Text(
            frame, height=10, bg='#1e1e1e', fg='white',
            font=('Courier', 9), wrap=tk.WORD
        )
        self.routes_text.pack(fill=tk.BOTH, padx=10, pady=5)
        
    def _build_stats_panel(self, parent):
        """Build statistics panel"""
        
        frame = tk.LabelFrame(
            parent, text="📊 Real-Time Statistics",
            bg='#2d2d2d', fg='white', font=('Arial', 12, 'bold')
        )
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Stats labels
        self.stats_labels = {}
        stats = [
            ("Step", "0"),
            ("Hour", "8:00"),
            ("Vehicles", "0"),
            ("Avg Speed", "0 km/h"),
            ("Avg Queue", "0"),
            ("Congestion", "0.00"),
            ("Completed", "0"),
        ]
        
        for stat_name, default_value in stats:
            stat_frame = tk.Frame(frame, bg='#2d2d2d')
            stat_frame.pack(fill=tk.X, padx=10, pady=3)
            
            tk.Label(
                stat_frame, text=f"{stat_name}:",
                bg='#2d2d2d', fg='#888', width=12, anchor='w'
            ).pack(side=tk.LEFT)
            
            label = tk.Label(
                stat_frame, text=default_value,
                bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'),
                anchor='w'
            )
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.stats_labels[stat_name] = label
        
    def _build_visualization_panel(self, parent):
        """Build main visualization panel"""
        
        # Notebook for tabs
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Traffic Grid
        grid_frame = tk.Frame(notebook, bg='#1e1e1e')
        notebook.add(grid_frame, text="Traffic Grid")
        
        # Canvas for grid
        self.grid_canvas = tk.Canvas(
            grid_frame, bg='#1e1e1e', highlightthickness=0
        )
        self.grid_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 2: Performance Graphs
        graph_frame = tk.Frame(notebook, bg='#1e1e1e')
        notebook.add(graph_frame, text="Performance")
        
        # Matplotlib figure
        self.fig = Figure(figsize=(10, 6), facecolor='#1e1e1e')
        self.canvas = FigureCanvasTkAgg(self.fig, graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Create subplots
        self.ax_speed = self.fig.add_subplot(311)
        self.ax_queue = self.fig.add_subplot(312)
        self.ax_congestion = self.fig.add_subplot(313)
        
        for ax in [self.ax_speed, self.ax_queue, self.ax_congestion]:
            ax.set_facecolor('#2d2d2d')
            ax.tick_params(colors='white')
            ax.spines['bottom'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        self.ax_speed.set_ylabel('Speed (km/h)', color='white')
        self.ax_queue.set_ylabel('Avg Queue', color='white')
        self.ax_congestion.set_ylabel('Congestion', color='white')
        self.ax_congestion.set_xlabel('Step', color='white')
        
    def start_simulation(self):
        """Start the simulation"""
        if self.simulation_running:
            return
        
        self.simulation_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        
        # Create coordinator
        fixed_mode = (self.mode_var.get() == "Fixed")
        self.coordinator = TrafficCoordinator(self.config, fixed_time_mode=fixed_mode)
        
        # Start simulation thread
        self.simulation_thread = threading.Thread(target=self._run_simulation, daemon=True)
        self.simulation_thread.start()
        
        # Start UI update
        self._update_ui()
        
    def stop_simulation(self):
        """Stop the simulation"""
        self.simulation_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        
    def reset_simulation(self):
        """Reset the simulation"""
        self.stop_simulation()
        self.coordinator = None
        self.speed_history.clear()
        self.congestion_history.clear()
        self.queue_history.clear()
        self.step_history.clear()
        self.routes_text.delete(1.0, tk.END)
        self.grid_canvas.delete("all")
        self._update_graphs()
        
    def _run_simulation(self):
        """Simulation loop (runs in separate thread)"""
        while self.simulation_running and self.coordinator:
            try:
                # Simulation speed control
                speed = self.speed_scale.get()
                delay = (101 - speed) / 1000.0  # 0.001 to 0.1 seconds
                
                # Step simulation
                self.coordinator.step()
                
                time.sleep(delay)
                
            except Exception as e:
                print(f"Simulation error: {e}")
                break
        
    def _update_ui(self):
        """Update UI elements (called periodically)"""
        if not self.simulation_running:
            return
        
        if self.coordinator:
            # Get latest metrics
            if self.coordinator.step_metrics:
                metrics = self.coordinator.step_metrics[-1]
                
                # Update stats
                self.stats_labels["Step"].config(text=str(metrics['step']))
                self.stats_labels["Hour"].config(text=f"{metrics['hour']:02d}:00")
                self.stats_labels["Vehicles"].config(text=str(metrics['total_vehicles']))
                self.stats_labels["Avg Speed"].config(text=f"{metrics['avg_speed']:.1f} km/h")
                self.stats_labels["Avg Queue"].config(text=f"{metrics['avg_queue']:.1f}")
                self.stats_labels["Congestion"].config(text=f"{metrics['avg_congestion']:.3f}")
                self.stats_labels["Completed"].config(text=str(metrics['vehicles_completed']))
                
                # Update history
                self.step_history.append(metrics['step'])
                self.speed_history.append(metrics['avg_speed'])
                self.queue_history.append(metrics['avg_queue'])
                self.congestion_history.append(metrics['avg_congestion'])
                
                # Keep last 200 points
                if len(self.step_history) > 200:
                    self.step_history.pop(0)
                    self.speed_history.pop(0)
                    self.queue_history.pop(0)
                    self.congestion_history.pop(0)
                
                # Update visualizations
                if metrics['step'] % 5 == 0:  # Update every 5 steps
                    self._draw_traffic_grid()
                    self._update_graphs()
        
        # Schedule next update
        self.root.after(100, self._update_ui)
        
    def _draw_traffic_grid(self):
        """Draw the traffic grid visualization"""
        if not self.coordinator:
            return
        
        self.grid_canvas.delete("all")
        
        rows = self.config.grid.rows
        cols = self.config.grid.cols
        
        # Calculate cell size
        canvas_width = self.grid_canvas.winfo_width()
        canvas_height = self.grid_canvas.winfo_height()
        
        if canvas_width < 100 or canvas_height < 100:
            return
        
        cell_size = min(canvas_width // (cols + 1), canvas_height // (rows + 1))
        offset_x = (canvas_width - cell_size * cols) // 2
        offset_y = (canvas_height - cell_size * rows) // 2
        
        # Draw intersections
        for r in range(rows):
            for c in range(cols):
                x = offset_x + c * cell_size
                y = offset_y + r * cell_size
                
                iid = self.coordinator.environment._intersection_id(r, c)
                intersection = self.coordinator.environment.intersections[iid]
                
                # Get queue level
                queue = intersection.total_queue
                
                # Color based on queue
                if queue < 3:
                    color = '#4CAF50'  # Green
                elif queue < 8:
                    color = '#FF9800'  # Orange
                else:
                    color = '#f44336'  # Red
                
                # Draw intersection
                self.grid_canvas.create_rectangle(
                    x, y, x + cell_size, y + cell_size,
                    fill=color, outline='white', width=2
                )
                
                # Draw queue count
                self.grid_canvas.create_text(
                    x + cell_size//2, y + cell_size//2,
                    text=f"{queue:.0f}", fill='white',
                    font=('Arial', int(cell_size//4), 'bold')
                )
                
                # Draw signal state (small circles at corners)
                signal_size = cell_size // 8
                signals = intersection.signals
                
                # North signal (top)
                sig_color = self._get_signal_color(signals.get(tk.N))
                self.grid_canvas.create_oval(
                    x + cell_size//2 - signal_size, y - signal_size,
                    x + cell_size//2 + signal_size, y + signal_size,
                    fill=sig_color, outline='white'
                )
        
        # Draw coordinate labels
        for r in range(rows):
            y = offset_y + r * cell_size + cell_size//2
            self.grid_canvas.create_text(
                offset_x - 20, y, text=str(r),
                fill='white', font=('Arial', 10)
            )
        
        for c in range(cols):
            x = offset_x + c * cell_size + cell_size//2
            self.grid_canvas.create_text(
                x, offset_y - 20, text=str(c),
                fill='white', font=('Arial', 10)
            )
        
    def _get_signal_color(self, signal):
        """Get color for signal phase"""
        if not signal:
            return 'gray'
        if signal.phase == SignalPhase.GREEN:
            return 'lime'
        elif signal.phase == SignalPhase.YELLOW:
            return 'yellow'
        else:
            return 'red'
        
    def _update_graphs(self):
        """Update performance graphs"""
        if not self.step_history:
            return
        
        # Clear axes
        self.ax_speed.clear()
        self.ax_queue.clear()
        self.ax_congestion.clear()
        
        # Plot data
        self.ax_speed.plot(self.step_history, self.speed_history, color='#4CAF50', linewidth=2)
        self.ax_queue.plot(self.step_history, self.queue_history, color='#FF9800', linewidth=2)
        self.ax_congestion.plot(self.step_history, self.congestion_history, color='#2196F3', linewidth=2)
        
        # Styling
        for ax in [self.ax_speed, self.ax_queue, self.ax_congestion]:
            ax.set_facecolor('#2d2d2d')
            ax.tick_params(colors='white')
            ax.grid(True, alpha=0.2, color='white')
        
        self.ax_speed.set_ylabel('Speed (km/h)', color='white')
        self.ax_queue.set_ylabel('Avg Queue', color='white')
        self.ax_congestion.set_ylabel('Congestion', color='white')
        self.ax_congestion.set_xlabel('Step', color='white')
        
        self.canvas.draw()
        
    def find_routes(self):
        """Find and display routes"""
        if not self.coordinator:
            messagebox.showwarning("Warning", "Please start simulation first!")
            return
        
        try:
            # Parse origin and destination
            origin_str = self.origin_entry.get().strip()
            dest_str = self.dest_entry.get().strip()
            
            origin = tuple(map(int, origin_str.split(',')))
            destination = tuple(map(int, dest_str.split(',')))
            
            # Get routes
            routes = self.coordinator.get_route_with_alternatives(origin, destination)
            
            # Display routes
            self.routes_text.delete(1.0, tk.END)
            self.routes_text.insert(tk.END, f"Routes from {origin} to {destination}\n")
            self.routes_text.insert(tk.END, "="*40 + "\n\n")
            
            for i, route in enumerate(routes):
                route_type = "PRIMARY" if i == 0 else f"ALT {i}"
                self.routes_text.insert(tk.END, f"[{route_type}]\n")
                
                summary = self.coordinator.environment.route_guidance.get_route_summary(route)
                self.routes_text.insert(tk.END, f"{summary}\n")
                
                path_str = " → ".join([f"({p[0]},{p[1]})" for p in route.path])
                self.routes_text.insert(tk.END, f"Path: {path_str}\n\n")
            
        except Exception as e:
            messagebox.showerror("Error", f"Invalid input: {e}")
        
    def run(self):
        """Start the GUI"""
        self.root.mainloop()


def main():
    """Launch the GUI"""
    app = TrafficControlGUI()
    app.run()


if __name__ == "__main__":
    main()