"""
run_baseline.py
Standalone baseline with GUARANTEED fixed 30-second timing
"""

import time
import random
import numpy as np
from config import SimulationConfig
from traffic_simulation import TrafficEnvironment
from models import Direction, SignalPhase

def run_baseline(config):
    """Pure fixed-time baseline - no agents, no learning"""
    
    env = TrafficEnvironment(config)
    metrics = []
    
    # Initialize all signals to fixed 30-second cycle
    cycle_time = 30
    phase_counters = {}
    
    for iid, intersection in env.intersections.items():
        phase_counters[iid] = {
            'elapsed': 0,
            'current_phase': 0  # 0=NS, 1=EW
        }
        # Start with NS green
        intersection.signals[Direction.NORTH].phase = SignalPhase.GREEN
        intersection.signals[Direction.SOUTH].phase = SignalPhase.GREEN
        intersection.signals[Direction.EAST].phase = SignalPhase.RED
        intersection.signals[Direction.WEST].phase = SignalPhase.RED
    
    print("="*70)
    print("  🚦 PURE FIXED-TIME BASELINE (30s cycle)")
    print("="*70)
    
    for step in range(config.total_steps):
        # Update environment
        env.step()
        
        # Update all signals with fixed timing
        for iid, intersection in env.intersections.items():
            counter = phase_counters[iid]
            counter['elapsed'] += 1
            
            if counter['elapsed'] >= cycle_time:
                # Switch phase
                counter['elapsed'] = 0
                counter['current_phase'] = 1 - counter['current_phase']
                
                if counter['current_phase'] == 0:  # NS
                    intersection.signals[Direction.NORTH].phase = SignalPhase.GREEN
                    intersection.signals[Direction.SOUTH].phase = SignalPhase.GREEN
                    intersection.signals[Direction.EAST].phase = SignalPhase.RED
                    intersection.signals[Direction.WEST].phase = SignalPhase.RED
                else:  # EW
                    intersection.signals[Direction.NORTH].phase = SignalPhase.RED
                    intersection.signals[Direction.SOUTH].phase = SignalPhase.RED
                    intersection.signals[Direction.EAST].phase = SignalPhase.GREEN
                    intersection.signals[Direction.WEST].phase = SignalPhase.GREEN
        
        # Collect metrics
                # Collect metrics
        state = env.get_state_summary()
        
        # ✅ UPDATE: Calculate queue properly
        all_queues = []
        for iid, intersection in env.intersections.items():
            intersection.update_state(env.roads)  # ✅ CRITICAL: Update state first
            queue = sum(intersection.state.queue_lengths.values())
            all_queues.append(queue)
        
        metrics.append({
            **state,
            'avg_queue': float(np.mean(all_queues)) if all_queues else 0,
            'max_queue': float(np.max(all_queues)) if all_queues else 0,
            'avg_agent_reward': 0.0,
            'avg_epsilon': 1.0,
        })
        
        if step % 50 == 0:
            m = metrics[-1]
            print(f"  Step {step:4d} | "
                  f"Vehicles: {m['total_vehicles']:3d} | "
                  f"Speed: {m['avg_speed']:5.1f} km/h | "
                  f"Queue: {m['avg_queue']:5.1f} | "
                  f"Congestion: {m['avg_congestion']:.3f}")
    
    final = metrics[-1]
    print("\n" + "="*70)
    print("  📊 BASELINE FINAL REPORT")
    print("="*70)
    print(f"  Completion Rate: {final['vehicles_completed']/max(final['vehicles_spawned'],1)*100:.1f}%")
    print(f"  Average Speed: {final['avg_speed']:.2f} km/h")
    print(f"  Average Queue: {final['avg_queue']:.2f}")
    print(f"  Average Congestion: {final['avg_congestion']:.4f}")
    print("="*70)
    
    return metrics


if __name__ == "__main__":
    config = SimulationConfig()
    config.random_seed = 42
    random.seed(42)
    np.random.seed(42)
    
    start = time.time()
    metrics = run_baseline(config)
    print(f"\n⏱ Baseline completed in {time.time()-start:.2f} seconds\n")