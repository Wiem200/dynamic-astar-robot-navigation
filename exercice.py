
import heapq
import math
import random
import itertools
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# ============================================================
# 1. PARAMETRES DE LA SIMULATION
# ============================================================

ROWS = 10
COLS = 17

STATIC_OBSTACLE_RATIO = 0.17
INITIAL_DYNAMIC_OBSTACLES = 3

# Nombre maximal de tentatives pour retrouver un chemin
MAX_GENERATION_ATTEMPTS = 200

# Nombre maximal de cycles d'attente si aucun chemin n'existe
MAX_WAIT_CYCLES = 30

# Vitesse de la simulation
ANIMATION_DELAY = 0.75

# Activer ou désactiver la simulation graphique
SHOW_ANIMATION = True


# ============================================================
# 2. LES HUIT DIRECTIONS
# ============================================================

DIRECTIONS = [
    (-1, 0),   # Haut
    (1, 0),    # Bas
    (0, -1),   # Gauche
    (0, 1),    # Droite
    (-1, -1),  # Haut-gauche
    (-1, 1),   # Haut-droite
    (1, -1),   # Bas-gauche
    (1, 1)     # Bas-droite
]


# ============================================================
# 3. DISTANCE EUCLIDIENNE : HEURISTIQUE H(N)
# ============================================================

def heuristic(node, goal):
    """
    Calcule la distance euclidienne entre
    le nœud actuel et la destination.
    """

    x1, y1 = node
    x2, y2 = goal

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# ============================================================
# 4. COUT DU DEPLACEMENT
# ============================================================

def movement_cost(current, neighbor):

    dx = abs(current[0] - neighbor[0])
    dy = abs(current[1] - neighbor[1])

    # Déplacement diagonal
    if dx == 1 and dy == 1:
        return math.sqrt(2)

    # Déplacement horizontal ou vertical
    return 1.0


# ============================================================
# 5. VERIFICATION DES POSITIONS
# ============================================================

def is_inside_grid(position):

    row, col = position

    return (
            0 <= row < ROWS and
            0 <= col < COLS
    )


def is_walkable(position, obstacles):

    return (
            is_inside_grid(position) and
            position not in obstacles
    )


# ============================================================
# 6. VERIFICATION DES DEPLACEMENTS DIAGONAUX
# ============================================================

def can_move(current, neighbor, obstacles):

    if not is_walkable(neighbor, obstacles):
        return False

    dx = neighbor[0] - current[0]
    dy = neighbor[1] - current[1]

    # Pour une diagonale, vérifier les deux
    # cellules adjacentes afin d'éviter de
    # traverser le coin de deux obstacles.

    if dx != 0 and dy != 0:

        side1 = (current[0] + dx, current[1])
        side2 = (current[0], current[1] + dy)

        if side1 in obstacles or side2 in obstacles:
            return False

    return True


# ============================================================
# 7. RECONSTRUCTION DU CHEMIN
# ============================================================

def reconstruct_path(came_from, current):

    path = [current]

    while current in came_from:

        current = came_from[current]
        path.append(current)

    path.reverse()

    return path


# ============================================================
# 8. ALGORITHME A*
# ============================================================

def astar(start, goal, obstacles):

    # OPEN : file de priorité des nœuds à explorer
    open_list = []

    # CLOSED : nœuds déjà explorés
    closed_set = set()

    # Parent de chaque nœud
    came_from = {}

    # Coût réel depuis le départ
    g_score = {start: 0.0}

    # Coût estimé
    f_score = heuristic(start, goal)

    counter = itertools.count()

    heapq.heappush(
        open_list,
        (f_score, next(counter), start)
    )

    explored_count = 0

    while open_list:

        current_f, _, current = heapq.heappop(open_list)

        # Ignorer une ancienne entrée de la file
        if current in closed_set:
            continue

        # La destination est atteinte
        if current == goal:

            path = reconstruct_path(
                came_from,
                current
            )

            return path, g_score[current], explored_count

        closed_set.add(current)
        explored_count += 1

        # Examiner les huit voisins
        for dx, dy in DIRECTIONS:

            neighbor = (
                current[0] + dx,
                current[1] + dy
            )

            # Vérifier si le déplacement est autorisé
            if not can_move(current, neighbor, obstacles):
                continue

            if neighbor in closed_set:
                continue

            # Calculer le coût réel
            tentative_g = (
                    g_score[current] +
                    movement_cost(current, neighbor)
            )

            # Vérifier si ce chemin est meilleur
            if tentative_g < g_score.get(neighbor, float("inf")):

                came_from[neighbor] = current

                g_score[neighbor] = tentative_g

                # f(n) = g(n) + h(n)
                f = (
                        tentative_g +
                        heuristic(neighbor, goal)
                )

                heapq.heappush(
                    open_list,
                    (f, next(counter), neighbor)
                )

    # Aucun chemin trouvé
    return None, float("inf"), explored_count


# ============================================================
# 9. GENERATION ALEATOIRE DE LA GRILLE
# ============================================================

def generate_environment():

    all_positions = [
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
    ]

    for attempt in range(MAX_GENERATION_ATTEMPTS):

        start, goal = random.sample(all_positions, 2)

        available = [
            p for p in all_positions
            if p != start and p != goal
        ]

        obstacle_count = int(
            ROWS * COLS * STATIC_OBSTACLE_RATIO
        )

        static_obstacles = set(
            random.sample(available, obstacle_count)
        )

        # Vérifier qu'un chemin existe avant de commencer
        test_path, _, _ = astar(
            start,
            goal,
            static_obstacles
        )

        if test_path is not None:

            free_positions = [
                p for p in available
                if p not in static_obstacles
            ]

            dynamic_obstacles = set(
                random.sample(
                    free_positions,
                    min(
                        INITIAL_DYNAMIC_OBSTACLES,
                        len(free_positions)
                    )
                )
            )

            # Vérifier également le chemin initial
            initial_path, _, _ = astar(
                start,
                goal,
                static_obstacles | dynamic_obstacles
            )

            if initial_path is not None:

                return (
                    start,
                    goal,
                    static_obstacles,
                    dynamic_obstacles
                )

    raise RuntimeError(
        "Impossible de générer une grille accessible. "
        "Réduisez le nombre d'obstacles."
    )


# ============================================================
# 10. MISE A JOUR DES OBSTACLES DYNAMIQUES
# ============================================================

def update_dynamic_obstacles(
        dynamic_obstacles,
        static_obstacles,
        robot,
        goal
):

    dynamic_obstacles = set(dynamic_obstacles)

    # Les obstacles dynamiques peuvent disparaître
    if dynamic_obstacles and random.random() < 0.20:

        obstacle = random.choice(
            list(dynamic_obstacles)
        )

        dynamic_obstacles.remove(obstacle)

    # Les obstacles dynamiques peuvent se déplacer
    if dynamic_obstacles and random.random() < 0.55:

        obstacle = random.choice(
            list(dynamic_obstacles)
        )

        dynamic_obstacles.remove(obstacle)

        possible_positions = []

        for dx, dy in DIRECTIONS:

            new_position = (
                obstacle[0] + dx,
                obstacle[1] + dy
            )

            if (
                    is_inside_grid(new_position)
                    and new_position not in static_obstacles
                    and new_position not in dynamic_obstacles
                    and new_position != robot
                    and new_position != goal
            ):
                possible_positions.append(new_position)

        if possible_positions:

            new_position = random.choice(
                possible_positions
            )

            dynamic_obstacles.add(new_position)

        else:

            dynamic_obstacles.add(obstacle)

    # De nouveaux obstacles peuvent apparaître
    if random.random() < 0.25:

        available = [
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if (
                    (r, c) not in static_obstacles
                    and (r, c) not in dynamic_obstacles
                    and (r, c) != robot
                    and (r, c) != goal
            )
        ]

        if available:

            dynamic_obstacles.add(
                random.choice(available)
            )

    return dynamic_obstacles


# ============================================================
# 11. VISUALISATION GRAPHIQUE
# ============================================================

def draw_grid(
        ax,
        start,
        goal,
        robot,
        static_obstacles,
        dynamic_obstacles,
        path,
        visited_path,
        iteration,
        total_cost,
        explored_total,
        replan_count
):

    # 0 : libre
    # 1 : obstacle fixe
    # 2 : obstacle dynamique
    # 3 : chemin calculé
    # 4 : chemin parcouru
    # 5 : départ
    # 6 : arrivée
    # 7 : robot

    grid = np.zeros((ROWS, COLS))

    for r, c in static_obstacles:
        grid[r, c] = 1

    for r, c in dynamic_obstacles:
        grid[r, c] = 2

    for r, c in path:
        if grid[r, c] == 0:
            grid[r, c] = 3

    for r, c in visited_path:
        if grid[r, c] not in (1, 2):
            grid[r, c] = 4

    grid[start] = 5
    grid[goal] = 6
    grid[robot] = 7

    colors = [
        "white",
        "black",
        "orange",
        "lightblue",
        "lightgreen",
        "green",
        "red",
        "blue"
    ]

    cmap = ListedColormap(colors)

    ax.clear()

    ax.imshow(
        grid,
        cmap=cmap,
        vmin=0,
        vmax=7,
        origin="upper"
    )

    ax.set_xticks(np.arange(-0.5, COLS, 1))
    ax.set_yticks(np.arange(-0.5, ROWS, 1))

    ax.grid(
        color="gray",
        linewidth=0.5
    )

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.set_title(
        f"A* - Simulation du robot\n"
        f"Etape : {iteration} | "
        f"Coût : {total_cost:.2f} | "
        f"Nœuds explorés : {explored_total} | "
        f"Replanifications : {replan_count}"
    )

    plt.pause(ANIMATION_DELAY)


# ============================================================
# 12. SIMULATION PRINCIPALE
# ============================================================

def simulation():

    print("\n===================================")
    print("       SIMULATION ROBOT A*")
    print("===================================\n")

    # Génération aléatoire
    start, goal, static_obstacles, dynamic_obstacles = (
        generate_environment()
    )

    robot = start

    print("Départ :", start)
    print("Destination :", goal)
    print("Obstacles fixes :", len(static_obstacles))
    print("Obstacles dynamiques :", len(dynamic_obstacles))

    # Calcul du premier chemin
    path, initial_cost, explored = astar(
        start,
        goal,
        static_obstacles | dynamic_obstacles
    )

    if path is None:

        print("Aucun chemin initial disponible.")
        return

    print("\nPremier chemin trouvé !")
    print("Coût initial :", round(initial_cost, 3))
    print("Nœuds explorés :", explored)

    # Métriques
    total_cost = 0.0
    explored_total = explored
    replan_count = 0
    steps = 0
    iteration = 0
    wait_cycles = 0

    visited_path = [robot]

    # Initialisation graphique
    if SHOW_ANIMATION:

        plt.ion()

        fig, ax = plt.subplots(figsize=(12, 8))

    # Boucle de déplacement
    while robot != goal:

        obstacles = (
                static_obstacles |
                dynamic_obstacles
        )

        # Si le chemin est absent ou bloqué,
        # recalculer avec A*
        if (
                path is None
                or len(path) < 2
                or path[1] in obstacles
                or not can_move(robot, path[1], obstacles)
        ):

            print("\nObstacle détecté ! Recalcul du chemin...")

            path, new_cost, explored = astar(
                robot,
                goal,
                obstacles
            )

            explored_total += explored
            replan_count += 1

            if path is None:

                wait_cycles += 1

                print(
                    "Aucun chemin disponible. "
                    "Le robot attend..."
                )

                if wait_cycles >= MAX_WAIT_CYCLES:

                    print(
                        "Arrêt : aucun chemin retrouvé "
                        "après plusieurs tentatives."
                    )

                    break

                # Faire évoluer les obstacles
                dynamic_obstacles = update_dynamic_obstacles(
                    dynamic_obstacles,
                    static_obstacles,
                    robot,
                    goal
                )

                continue

            wait_cycles = 0

            print(
                "Nouveau chemin trouvé. "
                "Coût estimé :",
                round(new_cost, 3)
            )

        # Déplacement d'une seule cellule
        next_position = path[1]

        move_cost = movement_cost(
            robot,
            next_position
        )

        robot = next_position

        total_cost += move_cost
        steps += 1
        iteration += 1

        visited_path.append(robot)

        # Retirer la position déjà atteinte du chemin
        path = path[1:]

        print(
            f"Etape {iteration} : {robot} | "
            f"Coût cumulé : {total_cost:.2f}"
        )

        # Les obstacles évoluent après le déplacement
        dynamic_obstacles = update_dynamic_obstacles(
            dynamic_obstacles,
            static_obstacles,
            robot,
            goal
        )

        # Affichage
        if SHOW_ANIMATION:

            draw_grid(
                ax,
                start,
                goal,
                robot,
                static_obstacles,
                dynamic_obstacles,
                path,
                visited_path,
                iteration,
                total_cost,
                explored_total,
                replan_count
            )

    # Résultats finaux
    print("\n===================================")
    print("         RESULTATS FINAUX")
    print("===================================")

    if robot == goal:

        print("Résultat : Destination atteinte !")

    else:

        print("Résultat : Simulation interrompue.")

    print("Départ :", start)
    print("Destination :", goal)
    print("Position finale :", robot)
    print("Nombre de déplacements :", steps)
    print("Coût réel du parcours :", round(total_cost, 3))
    print("Nœuds explorés au total :", explored_total)
    print("Nombre de replanifications :", replan_count)
    print("Obstacles fixes :", len(static_obstacles))
    print("Obstacles dynamiques :", len(dynamic_obstacles))

    if SHOW_ANIMATION:

        plt.ioff()
        plt.show()


# ============================================================
# 13. EXECUTION
# ============================================================

if __name__ == "__main__":

    random.seed()  # Nouvelle configuration aléatoire

    simulation()