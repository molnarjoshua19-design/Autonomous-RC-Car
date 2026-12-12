import numpy as np


class SteeringController:

    def __init__(self, kp=0.8):

        self.kp = kp

        # Weight each measurement point
        self.weights = {
            "near": 0.2,
            "middle": 0.3,
            "far": 0.5
        }

    def calculate_steering(self, track_data):

        total_error = 0.0
        total_weight = 0.0

        for point, weight in self.weights.items():

            data = track_data.get(point)

            if data is None:
                continue

            total_error += weight * data["error"]
            total_weight += weight

        # No track detected
        if total_weight == 0:
            return None

        # Normalize weighted error
        total_error /= total_weight

        # Proportional steering
        steering = self.kp * total_error

        # Limit steering to [-1, 1]
        steering = np.clip(
            steering,
            -1.0,
            1.0
        )

        return float(steering)