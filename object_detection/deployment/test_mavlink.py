
from pymavlink import mavutil

PORT = "/dev/ttyACM0"
BAUD = 115200

print("Connecting to Pixhawk...")

master = mavutil.mavlink_connection(PORT, baud=BAUD)

print("Waiting for heartbeat...")

heartbeat = master.wait_heartbeat(timeout=15)

if heartbeat is None:
    print("ERROR: No heartbeat received.")
    master.close()
    raise SystemExit(1)

print("\nPixhawk connected successfully!")
print(f"System ID: {master.target_system}")
print(f"Component ID: {master.target_component}")

print(f"Autopilot: {mavutil.mavlink.enums['MAV_AUTOPILOT'][heartbeat.autopilot].name}")
print(f"Vehicle type: {mavutil.mavlink.enums['MAV_TYPE'][heartbeat.type].name}")
print(f"Flight mode: {master.flightmode}")

armed = bool(
    heartbeat.base_mode
    & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
)

print(f"Armed: {armed}")

master.close()
