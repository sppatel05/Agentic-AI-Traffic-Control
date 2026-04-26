"""
signal_agent.py
✅ SIMPLIFIED 2-PHASE SYSTEM for faster convergence
"""

import random
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional

from config import RLConfig, SignalConfig
from models import Direction, SignalPhase
from communication import MessageBus, NeighborProtocol


@dataclass
class AgentState:
    ns_queue: int  # Combined North + South
    ew_queue: int  # Combined East + West
    phase: int     # 0 = NS green, 1 = EW green
    time_bin: int

    def to_tuple(self):
        return (self.ns_queue, self.ew_queue, self.phase, self.time_bin)


class SignalAction:
    KEEP = 0
    SWITCH = 1


class TrafficSignalAgent:

    def __init__(
        self,
        intersection,
        message_bus: MessageBus,
        rl_config: RLConfig,
        signal_config: SignalConfig,
        fixed_time_mode: bool = False
    ):

        self.intersection = intersection
        self.bus = message_bus
        self.rl_config = rl_config
        self.signal_config = signal_config
        self.fixed_time_mode = fixed_time_mode

        self.bus.register_agent(self.intersection.id)
        self.neighbor_protocol = NeighborProtocol(self.bus)

        # Simplified Q-table
        self.q_table: Dict[tuple, Dict[int, float]] = defaultdict(
            lambda: {
                SignalAction.KEEP: 0.0,
                SignalAction.SWITCH: 0.0,
            }
        )

        self.epsilon = rl_config.epsilon_start
        self.current_phase = 0  # 0 = NS, 1 = EW
        self.green_elapsed = 0
        self.total_reward = 0.0
        self.prev_state: Optional[AgentState] = None
        self.prev_action: Optional[int] = None

        self._activate_phase(0)

    def _bin_queue(self, q):
        """3-bin discretization"""
        if q <= 8:
            return 0
        elif q <= 20:
            return 1
        else:
            return 2

    def _get_time_bin(self, hour):
        if 8 <= hour <= 10 or 17 <= hour <= 20:
            return 1
        else:
            return 0

    def observe(self, roads, hour):
        self.intersection.update_state(roads)
        state = self.intersection.state

        ns_queue = (state.queue_lengths[Direction.NORTH] + 
                   state.queue_lengths[Direction.SOUTH])
        ew_queue = (state.queue_lengths[Direction.EAST] + 
                   state.queue_lengths[Direction.WEST])

        return AgentState(
            ns_queue=self._bin_queue(ns_queue),
            ew_queue=self._bin_queue(ew_queue),
            phase=self.current_phase,
            time_bin=self._get_time_bin(hour),
        )

    def select_action(self, state: AgentState):

        # Force switch at max green
        if self.green_elapsed >= self.signal_config.max_green_time:
            return SignalAction.SWITCH

        # Fixed-time baseline
        if self.fixed_time_mode:
            if self.green_elapsed >= 30:  # Back to 30s for fair comparison
                return SignalAction.SWITCH
            else:
                return SignalAction.KEEP

        # Must keep for minimum
        if self.green_elapsed < self.signal_config.min_green_time:
            return SignalAction.KEEP

        # Exploration
        if random.random() < self.epsilon:
            return random.choice([SignalAction.KEEP, SignalAction.SWITCH])

        # Exploitation
        q_vals = self.q_table[state.to_tuple()]
        return max(q_vals, key=q_vals.get)

    def execute_action(self, action):
        if action == SignalAction.KEEP:
            self.green_elapsed += 1
        elif action == SignalAction.SWITCH:
            self._switch_phase()

    def _activate_phase(self, phase):
        self.current_phase = phase
        self.green_elapsed = 0

        # Set all red first
        for d in Direction:
            self.intersection.signals[d].phase = SignalPhase.RED

        # Activate NS or EW
        if phase == 0:  # North-South
            self.intersection.signals[Direction.NORTH].phase = SignalPhase.GREEN
            self.intersection.signals[Direction.SOUTH].phase = SignalPhase.GREEN
        else:  # East-West
            self.intersection.signals[Direction.EAST].phase = SignalPhase.GREEN
            self.intersection.signals[Direction.WEST].phase = SignalPhase.GREEN

    def _switch_phase(self):
        new_phase = 1 - self.current_phase  # Toggle 0 <-> 1
        self._activate_phase(new_phase)

    def calculate_reward(self):
        """
        ✅ PROVEN WORKING VERSION
        """
        state = self.intersection.state
        
        throughput = sum(state.throughput.values())
        total_queue = sum(state.queue_lengths.values())

        reward = (
            3.0 * throughput
            - 0.9 * total_queue
        )

        if self.prev_action == SignalAction.SWITCH:
            reward -= 2.0

        if throughput > 0 and total_queue < 8:
            reward += 2.5

        return reward

    def learn(self, state, action, reward, next_state):
        if self.fixed_time_mode:
            print(f"⚠️ LEARN called but fixed_time_mode=True!")  # ✅ Should never print
            return

        # ... rest of learning code
        key = state.to_tuple()
        next_key = next_state.to_tuple()

        current_q = self.q_table[key][action]
        max_next = max(self.q_table[next_key].values())

        new_q = current_q + self.rl_config.learning_rate * (
            reward + self.rl_config.discount_factor * max_next - current_q
        )

        self.q_table[key][action] = new_q

        self.epsilon = max(
            self.rl_config.epsilon_end,
            self.epsilon * self.rl_config.epsilon_decay
        )

        self.total_reward += reward

    
    def step(self, roads, hour):
        # ✅ DEBUG: Verify mode
        if self.intersection.id == "I_0_0" and self.green_elapsed == 0:
            mode = "FIXED" if self.fixed_time_mode else "AI"
            print(f"[{mode}] Step | Green: {self.green_elapsed} | Epsilon: {self.epsilon:.3f}")

        state = self.observe(roads, hour)
        # ... rest of step
        state = self.observe(roads, hour)

        if self.prev_state is not None:
            reward = self.calculate_reward()
            self.learn(self.prev_state, self.prev_action, reward, state)

        action = self.select_action(state)
        self.execute_action(action)

        self.prev_state = state
        self.prev_action = action

    def get_metrics(self):
        return {
            "agent_id": self.intersection.id,
            "total_reward": self.total_reward,
            "epsilon": self.epsilon,
            "q_states": len(self.q_table),
        }