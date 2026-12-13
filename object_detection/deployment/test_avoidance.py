from avoidance_logic import decide_action

tests = [
    [],
    [{"distance": 1.5, "position": "CENTER", "clipped": False}],
    [{"distance": 0.9, "position": "LEFT", "clipped": False}],
    [{"distance": 0.9, "position": "RIGHT", "clipped": False}],
    [{"distance": 0.8, "position": "CENTER", "clipped": False}],
    [{"distance": 0.4, "position": "CENTER", "clipped": False}],
    []
]

for i, obstacles in enumerate(tests):
    action = decide_action(obstacles)
    print(f"Test {i + 1}: {action}")