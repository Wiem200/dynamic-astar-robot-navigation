# Dynamic A* Robot Pathfinding Simulation

An interactive 2D grid simulation in Python that uses the **A\*** pathfinding algorithm with **Euclidean distance** heuristic and **8-directional movement** (including corner-cutting checks) to navigate a robot toward a goal while adapting to **dynamic obstacles** that appear, move, or disappear over time.

## Features
- **8-Directional A\* Search:** Uses Euclidean distance as $h(n)$, cardinal step cost of $1.0$, and diagonal step cost of $\sqrt{2}$.
- **Corner-Cut Prevention:** Blocks diagonal steps if either adjacent orthogonal cell contains an obstacle.
- **Dynamic Replanning:** Recalculates the path when the next planned step becomes blocked, with a configurable wait-cycle limit if no path is immediately available.
- **Live Matplotlib Visualization:** Displays the start/goal points, robot position, static and dynamic obstacles, planned path, traversed path, step count, cumulative cost, explored nodes, and replanning count.

## Requirements
- Python 3.9+
- `numpy`
- `matplotlib`

Install dependencies:
```bash
pip install numpy matplotlib