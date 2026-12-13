
AVOIDANCE_DISTANCE = 1.20
STOP_DISTANCE = 0.50


def decide_action(obstacles):

    # No detected obstacles
    if not obstacles:
        return "STRAIGHT"

    # Stop if any obstacle is too close or clipped
    for obstacle in obstacles:

        if obstacle.get("clipped", False):
            return "STOP"

        if obstacle["distance"] <= STOP_DISTANCE:
            return "STOP"

    # Find obstacles within avoidance range
    nearby = [
        obstacle for obstacle in obstacles
        if obstacle["distance"] <= AVOIDANCE_DISTANCE
    ]

    if not nearby:
        return "STRAIGHT"

    # Identify occupied zones
    positions = {obstacle["position"] for obstacle in nearby}

    # Both sides blocked
    if "LEFT" in positions and "RIGHT" in positions:
        return "STOP"

    # Obstacle on left
    if "LEFT" in positions:
        return "TURN RIGHT"

    # Obstacle on right
    if "RIGHT" in positions:
        return "TURN LEFT"

    # Center obstacle
    if "CENTER" in positions:
        return "TURN LEFT"

    return "STOP"
