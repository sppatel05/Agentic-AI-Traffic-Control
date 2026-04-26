"""
metrics.py
✅ UPDATED: Steady-state comparison + Queue reduction metric + Comparison plots
"""

import numpy as np
import matplotlib.pyplot as plt
import os


class PerformanceAnalyzer:

    def __init__(self):
        self.metrics_history = []
        self.baseline_metrics = []

    def add_step_metrics(self, metrics, is_baseline=False):
        if is_baseline:
            self.baseline_metrics.append(metrics)
        else:
            self.metrics_history.append(metrics)

    def calculate_kpis(self):

        if not self.metrics_history:
            return {}

        vehicles = [m["total_vehicles"] for m in self.metrics_history]
        waiting = [m["vehicles_waiting"] for m in self.metrics_history]
        speeds = [m["avg_speed"] for m in self.metrics_history]
        congestion = [m["avg_congestion"] for m in self.metrics_history]
        queues = [m["avg_queue"] for m in self.metrics_history]

        final = self.metrics_history[-1]

        return {
            "throughput": {
                "total_completed": final.get("vehicles_completed", 0),
                "completion_rate":
                    final.get("vehicles_completed", 0) /
                    max(final.get("vehicles_spawned", 1), 1)
            },
            "efficiency": {
                "avg_speed": float(np.mean(speeds)),
                "speed_std": float(np.std(speeds)),
                "avg_travel_time": final.get("avg_travel_time", 0),
                "avg_waiting_time": final.get("avg_waiting_time", 0),
            },
            "congestion": {
                "avg_congestion": float(np.mean(congestion)),
                "max_congestion": float(np.max(congestion)),
                "avg_queue": float(np.mean(queues)),
                "max_queue": float(np.max(queues)),
            },
            "waiting": {
                "avg_waiting": float(np.mean(waiting)),
                "max_waiting": float(np.max(waiting)),
                "waiting_ratio":
                    float(np.mean([w / max(v, 1)
                                   for w, v in zip(waiting, vehicles)]))
            }
        }

    # ─────────────────────────────────────────
    # ✅ STEADY-STATE COMPARISON
    # ─────────────────────────────────────────
    def compare_with_baseline(self, steady_state_window=300):
        """
        Compare using last N steps (after learning converges)
        """

        if not self.baseline_metrics:
            return {"comparison_available": False}

        # Use last N steps
        ai_recent = self.metrics_history[-steady_state_window:]
        base_recent = self.baseline_metrics[-steady_state_window:]

        ai_speeds = [m["avg_speed"] for m in ai_recent]
        base_speeds = [m["avg_speed"] for m in base_recent]

        ai_wait = [m["vehicles_waiting"] for m in ai_recent]
        base_wait = [m["vehicles_waiting"] for m in base_recent]

        ai_cong = [m["avg_congestion"] for m in ai_recent]
        base_cong = [m["avg_congestion"] for m in base_recent]

        ai_queue = [m["avg_queue"] for m in ai_recent]
        base_queue = [m["avg_queue"] for m in base_recent]

        return {
            "comparison_available": True,
            
            "speed_improvement_%":
                (np.mean(ai_speeds) - np.mean(base_speeds)) /
                max(np.mean(base_speeds), 0.01) * 100,

            "waiting_reduction_%":
                (np.mean(base_wait) - np.mean(ai_wait)) /
                max(np.mean(base_wait), 0.01) * 100,

            "congestion_reduction_%":
                (np.mean(base_cong) - np.mean(ai_cong)) /
                max(np.mean(base_cong), 0.01) * 100,

            "queue_reduction_%":
                (np.mean(base_queue) - np.mean(ai_queue)) /
                max(np.mean(base_queue), 0.01) * 100,
        }

    def generate_report(self):

        kpis = self.calculate_kpis()
        if not kpis:
            return "No data available."

        lines = [
            "=" * 60,
            "PERFORMANCE ANALYSIS REPORT",
            "=" * 60,
            "",
            f"Completion Rate: {kpis['throughput']['completion_rate']:.2%}",
            f"Average Speed: {kpis['efficiency']['avg_speed']:.2f} km/h",
            f"Speed Std Dev: {kpis['efficiency']['speed_std']:.2f}",
            f"Average Congestion: {kpis['congestion']['avg_congestion']:.4f}",
            f"Average Queue: {kpis['congestion']['avg_queue']:.2f}",
            f"Waiting Ratio: {kpis['waiting']['waiting_ratio']:.2%}",
            ""
        ]

        comparison = self.compare_with_baseline()

        if comparison.get("comparison_available"):
            lines += [
                "AI vs BASELINE (Steady-State):",
                f"Speed Improvement: {comparison['speed_improvement_%']:.2f}%",
                f"Waiting Reduction: {comparison['waiting_reduction_%']:.2f}%",
                f"Congestion Reduction: {comparison['congestion_reduction_%']:.2f}%",
                f"Queue Reduction: {comparison['queue_reduction_%']:.2f}%",
            ]

        lines.append("=" * 60)

        return "\n".join(lines)

    # ─────────────────────────────────────────
    # ✅ COMPARISON PLOTS
    # ─────────────────────────────────────────
    def plot_comparison(self, folder="analysis_plots"):
        """
        Side-by-side AI vs Baseline
        """

        if not self.baseline_metrics:
            return

        os.makedirs(folder, exist_ok=True)

        steps = list(range(min(len(self.metrics_history), 
                              len(self.baseline_metrics))))

        ai_speeds = [self.metrics_history[i]["avg_speed"] 
                     for i in steps]
        base_speeds = [self.baseline_metrics[i]["avg_speed"] 
                       for i in steps]

        ai_cong = [self.metrics_history[i]["avg_congestion"] 
                   for i in steps]
        base_cong = [self.baseline_metrics[i]["avg_congestion"] 
                     for i in steps]

        ai_queue = [self.metrics_history[i]["avg_queue"] 
                    for i in steps]
        base_queue = [self.baseline_metrics[i]["avg_queue"] 
                      for i in steps]

        # Speed comparison
        plt.figure(figsize=(10, 5))
        plt.plot(steps, ai_speeds, label="AI", linewidth=2, color='blue')
        plt.plot(steps, base_speeds, label="Baseline", 
                 linewidth=2, linestyle="--", color='red')
        plt.title("Speed: AI vs Baseline", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Speed (km/h)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/speed_comparison.png", dpi=300)
        plt.close()

        # Congestion comparison
        plt.figure(figsize=(10, 5))
        plt.plot(steps, ai_cong, label="AI", linewidth=2, color='blue')
        plt.plot(steps, base_cong, label="Baseline", 
                 linewidth=2, linestyle="--", color='red')
        plt.title("Congestion: AI vs Baseline", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Congestion")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/congestion_comparison.png", dpi=300)
        plt.close()

        # Queue comparison
        plt.figure(figsize=(10, 5))
        plt.plot(steps, ai_queue, label="AI", linewidth=2, color='blue')
        plt.plot(steps, base_queue, label="Baseline", 
                 linewidth=2, linestyle="--", color='red')
        plt.title("Queue Length: AI vs Baseline", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Queue Length")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/queue_comparison.png", dpi=300)
        plt.close()

        print(f"✅ Comparison graphs saved to {folder}/")

    def generate_graphs(self, folder="analysis_plots"):

        if not self.metrics_history:
            return

        os.makedirs(folder, exist_ok=True)

        steps = list(range(len(self.metrics_history)))

        speeds = [m["avg_speed"] for m in self.metrics_history]
        congestion = [m["avg_congestion"] for m in self.metrics_history]
        queues = [m["avg_queue"] for m in self.metrics_history]

        completed = [m["vehicles_completed"] for m in self.metrics_history]
        spawned = [m["vehicles_spawned"] for m in self.metrics_history]
        completion = [
            (c / max(s, 1)) * 100 for c, s in zip(completed, spawned)
        ]

        rewards = [m.get("avg_agent_reward", 0)
                   for m in self.metrics_history]

        epsilons = [m.get("avg_epsilon", 0)
                    for m in self.metrics_history]

        # Speed
        plt.figure(figsize=(8, 5))
        plt.plot(steps, speeds, linewidth=2)
        plt.title("Average Speed Over Time", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Speed (km/h)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/speed.png", dpi=300)
        plt.close()

        # Congestion
        plt.figure(figsize=(8, 5))
        plt.plot(steps, congestion, linewidth=2, color='orange')
        plt.title("Congestion Over Time", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Congestion")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/congestion.png", dpi=300)
        plt.close()

        # Completion
        plt.figure(figsize=(8, 5))
        plt.plot(steps, completion, linewidth=2, color='green')
        plt.title("Completion Rate (%)", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Completion Rate")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/completion.png", dpi=300)
        plt.close()

        # Reward Convergence
        plt.figure(figsize=(8, 5))
        plt.plot(steps, rewards, linewidth=2, color='purple')
        plt.title("Reward Convergence", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Avg Reward")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/reward.png", dpi=300)
        plt.close()

        # Epsilon Decay
        plt.figure(figsize=(8, 5))
        plt.plot(steps, epsilons, linewidth=2, color='red')
        plt.title("Epsilon Decay", fontsize=14, fontweight='bold')
        plt.xlabel("Step")
        plt.ylabel("Epsilon")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{folder}/epsilon.png", dpi=300)
        plt.close()

        print(f"✅ Graphs saved to {folder}/")