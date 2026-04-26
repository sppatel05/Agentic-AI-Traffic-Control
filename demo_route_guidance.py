"""
demo_route_guidance.py
Demonstrates dynamic route guidance with congestion avoidance
"""

from config import SimulationConfig
from coordinator import TrafficCoordinator
import time


def demo_route_guidance():
    """
    Run simulation and demonstrate route guidance
    """
    
    config = SimulationConfig()
    config.total_steps = 500  # Shorter demo
    
    coordinator = TrafficCoordinator(config, fixed_time_mode=False)
    
    print("\n" + "="*70)
    print("🚦 ROUTE GUIDANCE SYSTEM DEMO")
    print("="*70 + "\n")
    
    # Run simulation for a bit to generate traffic
    print("🚗 Building traffic conditions...\n")
    for step in range(200):
        coordinator.step()
    
    print("\n✅ Traffic conditions established\n")
    
    # Demo 1: Cross-city route
    print("\n📍 DEMO 1: Cross-City Route")
    coordinator.display_route_guidance(
        origin=(0, 0),
        destination=(3, 3)
    )
    
    # Demo 2: North-South route
    print("\n📍 DEMO 2: North-South Corridor")
    coordinator.display_route_guidance(
        origin=(0, 2),
        destination=(3, 2)
    )
    
    # Demo 3: East-West route
    print("\n📍 DEMO 3: East-West Corridor")
    coordinator.display_route_guidance(
        origin=(2, 0),
        destination=(2, 3)
    )
    
    # Show congestion map
    print("\n" + "="*70)
    print("🗺️  CURRENT NETWORK CONGESTION MAP")
    print("="*70 + "\n")
    
    for row in range(config.grid.rows):
        for col in range(config.grid.cols):
            iid = coordinator.environment._intersection_id(row, col)
            intersection = coordinator.environment.intersections[iid]
            queue = intersection.total_queue
            
            # Color-code congestion
            if queue < 3:
                status = "🟢"  # Low
            elif queue < 8:
                status = "🟡"  # Medium
            else:
                status = "🔴"  # High
            
            print(f"{status} ({row},{col}): Q={queue:.0f}", end="  ")
        print()
    
    print("\n" + "="*70)
    print("Legend: 🟢 Low congestion | 🟡 Medium | 🔴 High")
    print("="*70 + "\n")


if __name__ == "__main__":
    demo_route_guidance()