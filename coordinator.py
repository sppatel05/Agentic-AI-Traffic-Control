"""
coordinator.py
✅ CRITICAL FIX: Agents act BEFORE environment step
"""

from typing import Dict, List, Tuple, Optional
import numpy as np

from config import SimulationConfig
from models import Direction
from traffic_simulation import TrafficEnvironment
from signal_agent import TrafficSignalAgent
from communication import MessageBus, GreenWaveProtocol, AgentMessage, MessageType
from traffic_predictor import TrafficPredictor, TrafficDataPoint
from route_optimizer import RouteOptimizer


class TrafficCoordinator:

    def __init__(self,
                 config: SimulationConfig = None,
                 fixed_time_mode: bool = False):

        self.config = config or SimulationConfig()
        self.fixed_time_mode = fixed_time_mode

        self.environment = TrafficEnvironment(self.config)
        self.message_bus = MessageBus()
        self.predictor = TrafficPredictor(self.config.predictor)
        self.route_optimizer = RouteOptimizer(self.environment.graph)
        self.green_wave = GreenWaveProtocol(self.message_bus)

        self.step_metrics: List[Dict] = []
        self.agent_metrics: Dict[str, List[Dict]] = {}

        self.agents: Dict[str, TrafficSignalAgent] = {}
        self._create_agents()
    
    def get_route_with_alternatives(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int]
    ) -> List:
        """
        Get primary and alternative routes with real-time congestion
        """
        return self.environment.route_guidance.get_recommended_route(
            origin, destination, num_alternatives=3
        )
    
    def display_route_guidance(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int]
    ):
        """
        Display route guidance for user
        """
        routes = self.get_route_with_alternatives(origin, destination)
        
        print("\n" + "="*70)
        print(f"📍 ROUTE GUIDANCE: {origin} → {destination}")
        print("="*70)
        
        for i, route in enumerate(routes):
            route_type = "PRIMARY ROUTE" if i == 0 else f"ALTERNATIVE {i}"
            print(f"\n🚗 {route_type}:")
            print(f"   {self.environment.route_guidance.get_route_summary(route)}")
            print(f"   Path: {' → '.join([str(p) for p in route.path])}")
        
        print("="*70 + "\n")

    def _create_agents(self):
        for iid, intersection in self.environment.intersections.items():
            agent = TrafficSignalAgent(
                intersection=intersection,
                message_bus=self.message_bus,
                rl_config=self.config.rl,
                signal_config=self.config.signal,
                fixed_time_mode=self.fixed_time_mode  # ✅ Pass the mode
            )
            self.agents[iid] = agent
            self.predictor.register_intersection(iid)
            self.agent_metrics[iid] = []
            
            # ✅ DEBUG: Print mode verification
            if iid == "I_0_0":
                print(f"🔧 Agent {iid} created in mode: {'FIXED-TIME' if self.fixed_time_mode else 'AI'}")

    def _collect_predictor_data(self):
        for iid, intersection in self.environment.intersections.items():
            state = intersection.state
            total_queue = sum(state.queue_lengths.values())

            speeds = []
            for d, rid in intersection.incoming_roads.items():
                if rid and rid in self.environment.roads:
                    speeds.append(self.environment.roads[rid].avg_speed)

            avg_speed = np.mean(speeds) if speeds else 30.0

            max_capacity = (
                self.config.grid.max_capacity_per_lane *
                self.config.grid.lanes_per_direction * 4
            )

            congestion = min(1.0, sum(state.total_pcu.values()) / max(max_capacity, 1))

            dp = TrafficDataPoint(
                timestamp=self.environment.current_step,
                hour=self.environment.current_hour,
                day_of_week=0,
                is_peak=1 if self.environment.current_hour in [8, 9, 17, 18, 19] else 0,
                vehicle_count=total_queue,
                avg_speed=float(avg_speed),
                queue_length=total_queue,
                weather_factor=1.0,
                event_factor=1.0,
                congestion_level=congestion,
                intersection_id=iid,
            )

            self.predictor.add_observation(iid, dp)

    def _run_predictions(self):
        for iid in self.agents:
            buffer = self.predictor.data_buffer.get(iid, [])
            if len(buffer) < 5:
                continue

            latest = buffer[-1]
            predictions = self.predictor.predict_congestion(
                iid, latest, horizon_steps=3
            )

            anomaly = self.predictor.detect_anomaly(iid, latest)

            self.message_bus.send(AgentMessage(
                msg_type=MessageType.DEMAND_FORECAST,
                sender_id="coordinator",
                receiver_id=iid,
                payload={
                    "predictions": predictions,
                    "anomaly": anomaly,
                },
            ))

    def _check_green_wave_opportunities(self):
        rows, cols = self.config.grid.rows, self.config.grid.cols

        for r in range(rows):
            corridor = [
                self.environment._intersection_id(r, c)
                for c in range(cols)
            ]

            total_queue = sum(
                self.environment.intersections[iid].total_queue
                for iid in corridor
            )

            if total_queue > cols * 15:
                self.green_wave.request_green_wave(
                    corridor_id=f"EW_row_{r}",
                    intersections=corridor,
                    direction="EAST",
                    speed=35.0,
                )

    # ─────────────────────────────────────────
    # ✅ CRITICAL FIX: AGENTS FIRST
    # ─────────────────────────────────────────
    def step(self) -> Dict:

        # 1️⃣ Agents decide FIRST
        for agent in self.agents.values():
            agent.step(
                self.environment.roads,
                self.environment.current_hour
            )

        # 2️⃣ Then environment updates
        self.environment.step()

        # 3️⃣ ML data collection
        self._collect_predictor_data()

        # 4️⃣ Periodic predictions
        if self.environment.current_step % 10 == 0:
            self._run_predictions()
            self.predictor.periodic_retrain(self.environment.current_step)

        # 5️⃣ Green wave coordination
        if self.environment.current_step % 30 == 0:
            self._check_green_wave_opportunities()

        # 6️⃣ Collect metrics
        metrics = self._collect_metrics()
        self.step_metrics.append(metrics)

        return metrics

    def _collect_metrics(self) -> Dict:

        env = self.environment.get_state_summary()
        msg_stats = self.message_bus.get_stats()

        all_rewards = [a.total_reward for a in self.agents.values()]
        all_epsilons = [a.epsilon for a in self.agents.values()]

        all_queues = [
            self.environment.intersections[iid].total_queue
            for iid in self.environment.intersections
        ]

        metrics = {
            **env,
            "max_queue": max(all_queues) if all_queues else 0,
            "avg_queue": float(np.mean(all_queues)) if all_queues else 0,
            "total_messages": msg_stats.get("total_sent", 0),
            "avg_agent_reward": float(np.mean(all_rewards)) if all_rewards else 0,
            "avg_epsilon": float(np.mean(all_epsilons)) if all_epsilons else 0,
        }

        return metrics

    def run(self,
            steps: Optional[int] = None,
            callback=None) -> List[Dict]:

        total_steps = steps or self.config.total_steps

        print("=" * 70)
        print("  🚦 Indian AI Traffic Control System — Simulation Starting")
        print("=" * 70)
        print(f"  Mode: {'Fixed-Time Baseline' if self.fixed_time_mode else 'AI Learning'}")
        print(f"  Grid: {self.config.grid.rows}x{self.config.grid.cols}")
        print(f"  Intersections: {len(self.agents)}")
        print(f"  Roads: {len(self.environment.roads)}")
        print(f"  Steps: {total_steps}")
        print("=" * 70)

        for step in range(total_steps):
            metrics = self.step()

            if step % self.config.log_interval == 0:
                self._print_step_report(step, metrics)

            if callback:
                callback(step, metrics)

        self._print_final_report()

        return self.step_metrics

    def _print_step_report(self, step, metrics):

        print(f"\n  Step {step:4d} | "
              f"Hour: {metrics['hour']:2d}:00 | "
              f"Vehicles: {metrics['total_vehicles']:3d} | "
              f"Waiting: {metrics['vehicles_waiting']:3d} | "
              f"Avg Speed: {metrics['avg_speed']:5.1f} km/h | "
              f"Avg Queue: {metrics['avg_queue']:5.1f} | "
              f"Congestion: {metrics['avg_congestion']:.3f} | "
              f"Completed: {metrics['vehicles_completed']:4d}")

    def _print_final_report(self):

        if not self.step_metrics:
            return

        print("\n" + "=" * 70)
        print("  📊 FINAL SIMULATION REPORT")
        print("=" * 70)

        final = self.step_metrics[-1]

        print(f"\n  Total Steps Simulated:     {len(self.step_metrics)}")
        print(f"  Total Vehicles Spawned:    {final['vehicles_spawned']}")
        print(f"  Total Vehicles Completed:  {final['vehicles_completed']}")
        print(f"  Completion Rate:           "
              f"{final['vehicles_completed'] / max(final['vehicles_spawned'], 1) * 100:.1f}%")

        print(f"\n  Average Speed:             {final['avg_speed']:.2f} km/h")
        print(f"  Average Congestion:        {final['avg_congestion']:.4f}")
        print(f"  Average Queue Length:      {final['avg_queue']:.2f}")
        print(f"  Avg Agent Reward:          {final['avg_agent_reward']:.2f}")
        print(f"  Avg Epsilon:               {final['avg_epsilon']:.4f}")

        print("\n" + "=" * 70)

    def get_route_recommendation(self,
                                 origin: Tuple[int, int],
                                 destination: Tuple[int, int]):

        return self.route_optimizer.get_recommended_routes(
            origin, destination
        )