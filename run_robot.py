import requests
import math
import random
from collections import defaultdict
import numpy as np
from scipy.spatial import KDTree

class MaxStepRRT:
    def __init__(self, obstacles, robot_radius, width=600, height=650):
        self.robot_radius = robot_radius
        self.width = width
        self.height = height
        
        # Preprocess obstacles for ultra-fast collision detection
        self.obstacles = []
        for obs in obstacles:
            x, y, size = obs['x'], obs['y'], obs['size']
            radius = size + robot_radius
            self.obstacles.append({
                'x': x, 'y': y, 'r': radius, 'r_sq': radius * radius
            })
        
        # Create spatial grid for obstacles
        self.grid_size = 40
        self.obstacle_grid = defaultdict(list)
        for i, obs in enumerate(self.obstacles):
            x, y, r = obs['x'], obs['y'], obs['r']
            min_cell_x = int((x - r) // self.grid_size)
            max_cell_x = int((x + r) // self.grid_size)
            min_cell_y = int((y - r) // self.grid_size)
            max_cell_y = int((y + r) // self.grid_size)
            
            for cx in range(min_cell_x, max_cell_x + 1):
                for cy in range(min_cell_y, max_cell_y + 1):
                    self.obstacle_grid[(cx, cy)].append(i)
    
    def get_line_grid_cells(self, p1, p2):
        """Get all grid cells a line passes through using Bresenham-like algorithm"""
        x1, y1 = p1
        x2, y2 = p2
        
        # Convert to grid coordinates
        gx1, gy1 = int(x1 // self.grid_size), int(y1 // self.grid_size)
        gx2, gy2 = int(x2 // self.grid_size), int(y2 // self.grid_size)
        
        cells = set()
        
        # Bresenham line algorithm for grid cells
        dx = abs(gx2 - gx1)
        dy = abs(gy2 - gy1)
        x, y = gx1, gy1
        x_inc = 1 if gx1 < gx2 else -1
        y_inc = 1 if gy1 < gy2 else -1
        error = dx - dy
        
        cells.add((x, y))
        
        while x != gx2 or y != gy2:
            e2 = 2 * error
            if e2 > -dy:
                error -= dy
                x += x_inc
            if e2 < dx:
                error += dx
                y += y_inc
            cells.add((x, y))
        
        return cells
    
    def line_intersects_obstacle_fast(self, p1, p2):
        """Ultra-fast line-obstacle collision detection"""
        # Get relevant obstacles using spatial grid
        cells = self.get_line_grid_cells(p1, p2)
        obstacles_to_check = set()
        for cell in cells:
            obstacles_to_check.update(self.obstacle_grid[cell])
        
        # Fast line-circle intersection
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1
        len_sq = dx * dx + dy * dy
        
        if len_sq == 0:
            # Point collision check
            for obs_idx in obstacles_to_check:
                obs = self.obstacles[obs_idx]
                d_sq = (x1 - obs['x'])**2 + (y1 - obs['y'])**2
                if d_sq <= obs['r_sq']:
                    return True
            return False
        
        # Line segment collision check
        for obs_idx in obstacles_to_check:
            obs = self.obstacles[obs_idx]
            ox, oy, r_sq = obs['x'], obs['y'], obs['r_sq']
            
            # Project obstacle center onto line
            t = ((ox - x1) * dx + (oy - y1) * dy) / len_sq
            t = max(0.0, min(1.0, t))
            
            # Find closest point on line segment
            closest_x = x1 + t * dx
            closest_y = y1 + t * dy
            
            # Check distance
            dist_sq = (closest_x - ox)**2 + (closest_y - oy)**2
            if dist_sq <= r_sq:
                return True
        
        return False
    
    def find_maximum_step_toward_target(self, start, target, min_step=10):
        """Find the maximum step we can take toward target without collision"""
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        max_dist = math.sqrt(dx*dx + dy*dy)
        
        if max_dist < min_step:
            return target if not self.line_intersects_obstacle_fast(start, target) else None
        
        # Normalize direction
        dir_x = dx / max_dist
        dir_y = dy / max_dist
        
        # Binary search for maximum valid step
        low = min_step
        high = min(max_dist, 200)  # Cap at reasonable maximum
        best_point = None
        
        # First check if we can go all the way
        if not self.line_intersects_obstacle_fast(start, target):
            return target
        
        # Binary search for maximum collision-free distance
        while high - low > 2:
            mid = (low + high) / 2
            test_point = (start[0] + mid * dir_x, start[1] + mid * dir_y)
            
            # Check bounds
            if not (self.robot_radius <= test_point[0] <= self.width - self.robot_radius and 
                    self.robot_radius <= test_point[1] <= self.height - self.robot_radius):
                high = mid
                continue
            
            if not self.line_intersects_obstacle_fast(start, test_point):
                low = mid
                best_point = test_point
            else:
                high = mid
        
        return best_point
    
    def is_point_valid(self, point):
        """Check if point is in bounds and not in collision"""
        x, y = point
        if not (self.robot_radius <= x <= self.width - self.robot_radius and 
                self.robot_radius <= y <= self.height - self.robot_radius):
            return False
        
        # Check collision with obstacles
        cell = (int(x // self.grid_size), int(y // self.grid_size))
        for obs_idx in self.obstacle_grid[cell]:
            obs = self.obstacles[obs_idx]
            d_sq = (x - obs['x'])**2 + (y - obs['y'])**2
            if d_sq <= obs['r_sq']:
                return False
        return True

def ultra_fast_rrt(start, goal, obstacles, robot_radius, max_iter=100000, min_step=15, width=600, height=650):
    """Ultra-fast RRT that takes maximum possible steps toward goal"""
    
    rrt = MaxStepRRT(obstacles, robot_radius, width, height)
    
    # FIRST: Try direct path to goal
    print("Checking direct path...")
    if not rrt.line_intersects_obstacle_fast(start, goal):
        print("Direct path found!")
        return [start, goal]
    
    # Initialize RRT with KDTree for ultra-fast nearest neighbor
    all_nodes = [start]
    recent_nodes = []
    node_points = np.array([start])
    tree = KDTree(node_points)
    parents = {start: None}
    
    print(f"Direct path blocked, using RRT with max {max_iter} iterations...")
    
    # Enhanced sampling strategy
    def get_smart_sample(iteration):
        rand_val = random.random()
        
        # Increase goal bias over time
        goal_bias = min(0.4 + iteration * 0.0002, 0.7)
        
        if rand_val < goal_bias:  # Strong bias toward goal
            return goal
        elif rand_val < goal_bias + 0.2:  # Sample along start-goal line
            t = random.uniform(0, 1)
            base_x = start[0] + t * (goal[0] - start[0])
            base_y = start[1] + t * (goal[1] - start[1])
            noise = 40
            return (base_x + random.uniform(-noise, noise),
                   base_y + random.uniform(-noise, noise))
        else:  # Uniform sampling in valid area
            return (random.uniform(robot_radius, width - robot_radius),
                   random.uniform(robot_radius, height - robot_radius))
    
    # Ultra-fast nearest neighbor using KDTree + recent brute force
    def find_nearest_efficient(target):
        # Query the tree for older nodes
        dist, idx = tree.query(target)
        nearest = all_nodes[idx]
        min_dist_sq = dist ** 2
        
        # Check recent nodes brute force
        for node in recent_nodes:
            d_sq = (node[0] - target[0])**2 + (node[1] - target[1])**2
            if d_sq < min_dist_sq:
                min_dist_sq = d_sq
                nearest = node
        
        return nearest
    
    # Main RRT loop
    for iteration in range(max_iter):
        # Get strategic sample
        target = get_smart_sample(iteration)
        
        # Find nearest node
        nearest = find_nearest_efficient(target)
        if nearest is None:
            continue
        
        # CRITICAL: Find maximum step toward target
        new_point = rrt.find_maximum_step_toward_target(nearest, target, min_step)
        
        if new_point is None:
            continue
        
        # Add the new node
        recent_nodes.append(new_point)
        parents[new_point] = nearest
        
        # Rebuild tree periodically
        if len(recent_nodes) >= 100:
            all_nodes.extend(recent_nodes)
            node_points = np.array(all_nodes)
            tree = KDTree(node_points)
            recent_nodes = []
        
        # Check if we can reach goal with maximum step
        max_step_to_goal = rrt.find_maximum_step_toward_target(new_point, goal, min_step)
        if max_step_to_goal == goal:
            # We can reach the goal!
            parents[goal] = new_point
            
            # Build path
            path = []
            current = goal
            while current is not None:
                path.append(current)
                current = parents.get(current)
            
            final_path = path[::-1]
            print(f"Path found in {iteration + 1} iterations with {len(final_path)} waypoints")
            return final_path
        
        # Periodically try direct connections to goal from multiple nodes
        if iteration % 100 == 0 and len(all_nodes) + len(recent_nodes) > 10:
            # Try connecting several recent nodes to goal
            candidates = recent_nodes[-5:] if recent_nodes else all_nodes[-5:]
            for node in candidates:
                if rrt.find_maximum_step_toward_target(node, goal, min_step) == goal:
                    parents[goal] = node
                    path = []
                    current = goal
                    while current is not None:
                        path.append(current)
                        current = parents.get(current)
                    final_path = path[::-1]
                    print(f"Direct connection found in {iteration + 1} iterations with {len(final_path)} waypoints")
                    return final_path
        
        # Progress indicator
        if iteration % 500 == 0 and iteration > 0:
            print(f"Iteration {iteration}, nodes: {len(all_nodes) + len(recent_nodes)}")
    
    print("Max iterations reached, no path found")
    return None

def main():
    url_obstacles = 'http://localhost:5001/obstacles'
    response = requests.get(url_obstacles)
    if response.status_code != 200:
        print("Error getting obstacles")
        return
    data = response.json()
    obstacles = data['obstacles']

    start = (320, 300)
    goal = (550, 80)
    robot_radius = 18
    
    print("Starting ultra-fast RRT pathfinding...")
    print(f"Start: {start}, Goal: {goal}")
    
    path = ultra_fast_rrt(start, goal, obstacles, robot_radius)
    
    if path is None:
        print("No path found")
        return
    
    print(f"\n✓ Path found with {len(path)} waypoints")
    for i, point in enumerate(path):
        print(f"  {i}: ({point[0]:.1f}, {point[1]:.1f})")
    
    # Execute path
    url_move = 'http://localhost:5001/move'
    print("\nExecuting path...")
    
    for i, p in enumerate(path[1:], 1):
        move_data = {'x': p[0], 'y': p[1]}
        response = requests.post(url_move, json=move_data)
        if response.status_code != 200:
            print(f"Error moving to waypoint {i}")
            return
        print(f"✓ Waypoint {i}/{len(path)-1}: Moved to ({p[0]:.1f}, {p[1]:.1f})")
    
    print("\n Goal reached successfully!")

if __name__ == "__main__":
    main()