"""
main.py
✅ Uses standalone baseline for fair comparison
"""

import time
from config import SimulationConfig
from coordinator import TrafficCoordinator
from metrics import PerformanceAnalyzer
from run_baseline import run_baseline


def main():
    print("\n" + "="*70)
    print("🚦 INDIAN AI TRAFFIC CONTROL SYSTEM")
    print("="*70 + "\n")

    config = SimulationConfig()
    analyzer = PerformanceAnalyzer()

    # ─────────────────────────────────────────
    # 1️⃣ AI LEARNING MODE
    # ─────────────────────────────────────────
    print("🤖 Running AI Learning Mode...\n")
    
    ai_coordinator = TrafficCoordinator(config, fixed_time_mode=False)
    
    start = time.time()
    ai_metrics = ai_coordinator.run()
    ai_time = time.time() - start

    for m in ai_metrics:
        analyzer.add_step_metrics(m, is_baseline=False)

    print(f"\n⏱ AI Learning completed in {ai_time:.2f} seconds\n")

    # ─────────────────────────────────────────
    # 2️⃣ STANDALONE BASELINE
    # ─────────────────────────────────────────
    print("="*70)
    print("🚦 Running Standalone Fixed-Time Baseline")
    print("="*70)

    base_metrics = run_baseline(config)

    for m in base_metrics:
        analyzer.add_step_metrics(m, is_baseline=True)

    # ─────────────────────────────────────────
    # 3️⃣ ANALYSIS
    # ─────────────────────────────────────────
    print("\n" + analyzer.generate_report())

    analyzer.generate_graphs()
    analyzer.plot_comparison()

    # ─────────────────────────────────────────
    # 4️⃣ FINAL COMPARISON
    # ─────────────────────────────────────────
    comparison = analyzer.compare_with_baseline()

    if comparison.get("comparison_available"):
        print("\n" + "="*60)
        print("🏆 AI vs BASELINE IMPROVEMENT")
        print(f"Speed Improvement: {comparison['speed_improvement_%']:.2f}%")
        print(f"Waiting Reduction: {comparison['waiting_reduction_%']:.2f}%")
        print(f"Congestion Reduction: {comparison['congestion_reduction_%']:.2f}%")
        print(f"Queue Reduction: {comparison['queue_reduction_%']:.2f}%")
        print("="*60 + "\n")


if __name__ == "__main__":
    main()