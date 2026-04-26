"""
route_guidance.py
Dynamic route guidance system with congestion-aware alternative routing
"""

import heapq
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

from models import Direction


@dataclass
class RouteInfo:
    """Information about a route"""
    path: List[Tuple[int, int]]  # List of (row, col) coordinates
    roads: List[str]              # List of road IDs
    total_distance: float
    estimated_time: float
    congestion_score: float
    is_alternative: bool = False


class RouteGuidanceSystem:
    """
    Real-time route guidance with congestion avoidance
    """
    
    def __init__(self, environment):
        self.environment = environment
        self.graph = environment.graph
        self.roads = environment.roads
        self.intersections = environment.intersections
        
        # Congestion thresholds
        self.HIGH_CONGESTION = 0.7
        self.MEDIUM_CONGESTION = 0.5
        
        # Route cache for performance
        self.route_cache: Dict[Tuple, List[RouteInfo]] = {}
        self.cache_valid_steps = 0
        self.cache_lifetime = 10  # Recalculate every 10 steps
        
    def get_recommended_route(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int],
        num_alternatives: int = 3
    ) -> List[RouteInfo]:
        """
        Get primary and alternative routes with real-time congestion
        
        Args:
            origin: Starting intersection (row, col)
            destination: Target intersection (row, col)
            num_alternatives: Number of alternative routes to generate
            
        Returns:
            List of RouteInfo objects, sorted by estimated time
        """
        
        # Check cache
        cache_key = (origin, destination)
        current_step = self.environment.current_step
        
        if (cache_key in self.route_cache and 
            current_step - self.cache_valid_steps < self.cache_lifetime):
            return self.route_cache[cache_key]
        
        routes = []
        
        # 1. Primary route (shortest + congestion-weighted)
        primary = self._find_optimal_route(origin, destination, weight_congestion=True)
        if primary:
            primary.is_alternative = False
            routes.append(primary)
        
        # 2. Alternative routes
        for i in range(num_alternatives):
            alt = self._find_alternative_route(
                origin, destination, 
                avoid_roads=self._get_roads_from_routes(routes),
                penalty_factor=0.3 * (i + 1)
            )
            if alt and alt.path != primary.path:
                alt.is_alternative = True
                routes.append(alt)
        
        # Sort by estimated time
        routes.sort(key=lambda r: r.estimated_time)
        
        # Cache results
        self.route_cache[cache_key] = routes
        self.cache_valid_steps = current_step
        
        return routes
    
    def _find_optimal_route(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int],
        weight_congestion: bool = True
    ) -> Optional[RouteInfo]:
        """
        A* pathfinding with real-time congestion weights
        """
        
        def heuristic(node):
            # Manhattan distance
            return abs(node[0] - destination[0]) + abs(node[1] - destination[1])
        
        def get_edge_cost(from_node, to_node):
            # Base distance cost
            road_id = self._get_road_id(from_node, to_node)
            if not road_id or road_id not in self.roads:
                return float('inf')
            
            road = self.roads[road_id]
            base_cost = road.length
            
            if not weight_congestion:
                return base_cost
            
            # Congestion penalty
            occupancy = road.occupancy
            avg_speed = road.avg_speed
            speed_limit = road.speed_limit
            
            # Time-based cost
            if avg_speed > 0:
                time_cost = base_cost / (avg_speed / 3.6)  # Convert to m/s
            else:
                time_cost = base_cost / (speed_limit / 3.6)
            
            # Congestion multiplier
            if occupancy > self.HIGH_CONGESTION:
                time_cost *= 2.5
            elif occupancy > self.MEDIUM_CONGESTION:
                time_cost *= 1.5
            
            return time_cost
        
        # A* algorithm
        open_set = [(0, origin)]
        came_from = {}
        g_score = {origin: 0}
        f_score = {origin: heuristic(origin)}
        
        while open_set:
            current_f, current = heapq.heappop(open_set)
            
            if current == destination:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                
                return self._create_route_info(path, origin, destination)
            
            # Explore neighbors
            for neighbor in self._get_neighbors(current):
                tentative_g = g_score[current] + get_edge_cost(current, neighbor)
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor)
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, neighbor))
        
        return None  # No path found
    
    def _find_alternative_route(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int],
        avoid_roads: List[str],
        penalty_factor: float = 0.3
    ) -> Optional[RouteInfo]:
        """
        Find alternative route avoiding specified roads
        """
        
        def get_edge_cost_with_avoidance(from_node, to_node):
            road_id = self._get_road_id(from_node, to_node)
            if not road_id or road_id not in self.roads:
                return float('inf')
            
            road = self.roads[road_id]
            base_cost = road.length
            
            # Heavy penalty for avoided roads
            if road_id in avoid_roads:
                base_cost *= (1 + penalty_factor * 10)
            
            # Congestion-based cost
            occupancy = road.occupancy
            avg_speed = max(road.avg_speed, 1.0)
            
            time_cost = base_cost / (avg_speed / 3.6)
            
            if occupancy > self.HIGH_CONGESTION:
                time_cost *= 2.0
            
            return time_cost
        
        # Modified A* with avoidance
        def heuristic(node):
            return abs(node[0] - destination[0]) + abs(node[1] - destination[1])
        
        open_set = [(0, origin)]
        came_from = {}
        g_score = {origin: 0}
        
        while open_set:
            current_f, current = heapq.heappop(open_set)
            
            if current == destination:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return self._create_route_info(path, origin, destination)
            
            for neighbor in self._get_neighbors(current):
                tentative_g = g_score[current] + get_edge_cost_with_avoidance(
                    current, neighbor
                )
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor)
                    heapq.heappush(open_set, (f, neighbor))
        
        return None
    
    def _create_route_info(
        self,
        path: List[Tuple[int, int]],
        origin: Tuple[int, int],
        destination: Tuple[int, int]
    ) -> RouteInfo:
        """
        Create RouteInfo object from path
        """
        roads = []
        total_distance = 0.0
        estimated_time = 0.0
        congestion_scores = []
        
        for i in range(len(path) - 1):
            road_id = self._get_road_id(path[i], path[i + 1])
            if road_id and road_id in self.roads:
                road = self.roads[road_id]
                roads.append(road_id)
                total_distance += road.length
                
                # Estimated time based on current speed
                avg_speed = max(road.avg_speed, 5.0)  # Min 5 km/h
                estimated_time += road.length / (avg_speed / 3.6)
                
                congestion_scores.append(road.occupancy)
        
        avg_congestion = sum(congestion_scores) / len(congestion_scores) if congestion_scores else 0.0
        
        return RouteInfo(
            path=path,
            roads=roads,
            total_distance=total_distance,
            estimated_time=estimated_time,
            congestion_score=avg_congestion
        )
    
    def _get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get valid neighboring intersections"""
        row, col = node
        neighbors = []
        
        # Check all 4 directions
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = row + dr, col + dc
            if (0 <= nr < self.environment.grid.rows and
                0 <= nc < self.environment.grid.cols):
                # Check if road exists
                road_id = self._get_road_id(node, (nr, nc))
                if road_id and road_id in self.roads:
                    neighbors.append((nr, nc))
        
        return neighbors
    
    def _get_road_id(
        self,
        from_node: Tuple[int, int],
        to_node: Tuple[int, int]
    ) -> Optional[str]:
        """Get road ID between two intersections"""
        return f"R_{from_node[0]}{from_node[1]}_to_{to_node[0]}{to_node[1]}"
    
    def _get_roads_from_routes(self, routes: List[RouteInfo]) -> List[str]:
        """Extract all road IDs from existing routes"""
        all_roads = []
        for route in routes:
            all_roads.extend(route.roads)
        return all_roads
    
    def should_reroute(
        self,
        vehicle_position: Tuple[int, int],
        current_route: List[Tuple[int, int]],
        destination: Tuple[int, int]
    ) -> Tuple[bool, Optional[RouteInfo]]:
        """
        Check if vehicle should be rerouted based on current conditions
        
        Returns:
            (should_reroute, new_route)
        """
        
        # Don't reroute if close to destination
        if abs(vehicle_position[0] - destination[0]) + \
           abs(vehicle_position[1] - destination[1]) <= 2:
            return False, None
        
        # Check congestion ahead on current route
        remaining_route = current_route[current_route.index(vehicle_position):]
        congestion_ahead = self._check_congestion_on_path(remaining_route)
        
        if congestion_ahead > self.HIGH_CONGESTION:
            # Find alternative
            alternatives = self.get_recommended_route(
                vehicle_position, destination, num_alternatives=2
            )
            
            if len(alternatives) >= 2:
                # Compare current vs alternative
                alternative = alternatives[1]  # First alternative
                
                if alternative.estimated_time < congestion_ahead * 100:  # Heuristic
                    return True, alternative
        
        return False, None
    
    def _check_congestion_on_path(self, path: List[Tuple[int, int]]) -> float:
        """Calculate average congestion on a path"""
        if len(path) < 2:
            return 0.0
        
        congestions = []
        for i in range(len(path) - 1):
            road_id = self._get_road_id(path[i], path[i + 1])
            if road_id and road_id in self.roads:
                congestions.append(self.roads[road_id].occupancy)
        
        return sum(congestions) / len(congestions) if congestions else 0.0
    
    def get_route_summary(self, route: RouteInfo) -> str:
        """Generate human-readable route summary"""
        mins = int(route.estimated_time / 60)
        secs = int(route.estimated_time % 60)
        
        congestion_level = "Low"
        if route.congestion_score > self.HIGH_CONGESTION:
            congestion_level = "High"
        elif route.congestion_score > self.MEDIUM_CONGESTION:
            congestion_level = "Medium"
        
        return (
            f"Distance: {route.total_distance:.0f}m | "
            f"Est. Time: {mins}m {secs}s | "
            f"Congestion: {congestion_level} ({route.congestion_score:.2f})"
        )