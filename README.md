# drone_v1

Repository: https://github.com/likelystudying/drone_v1
(Python package name: `pi-drone-sim`, import name: `pi_drone`)

Software stack for a small quadcopter meant to run on a Raspberry Pi. All
hardware is simulated: four ESC/motor channels on a PCA9685-style PWM board,
IMU, magnetometer, barometer, NMEA GPS, battery power monitor, downward lidar
and an SBUS RC receiver are mock devices sampling a 6-DOF physics model.

Dependencies: Python 3.10+, `numpy`. Tests need `pytest`.

```bash
pip install -e ".[dev]"
pytest
python -m pi_drone simulate                                   # built-in box mission
python -m pi_drone simulate --mission examples/orbit_inspection.json --csv run.csv
python -m pi_drone simulate --wind 6 2 --gust 1.5             # steady wind plus gusts
python -m pi_drone simulate --gps-loss-at 15                  # GPS dropout -> land in place
python -m pi_drone simulate --battery 0.27                    # low battery -> return to launch
python -m pi_drone simulate --motor-loss front_left@20:0.3    # 30 % thrust loss on one motor
python -m pi_drone plan examples/field_survey.json
python -m pi_drone plugins
```

## Layout

| Package | Role |
|---|---|
| `pi_drone.hal` | Device interfaces (`Motor`, `Imu`, `Magnetometer`, `Barometer`, `GpsReceiver`, `BatteryMonitor`, `Rangefinder`, `RcReceiver`), `DeviceRegistry`, NMEA 0183 encoder/parser |
| `pi_drone.hal.mock` | Simulated devices, mock I2C bus, PCA9685-style PWM, ESC pulse mapping, DShot framing, fault injection |
| `pi_drone.hal.pi` | Stubs for real Pi drivers (ICM-20948, BMP388, u-blox, PCA9685, INA226, TFmini, SBUS); raise until wired |
| `pi_drone.sim` | Quadrotor rigid-body dynamics (RK4, quaternions, drag), motor lag and voltage sag, LiPo battery, wind with Gauss-Markov gusts, ISA atmosphere, terrain, ground contact and crash detection |
| `pi_drone.control` | PID, cascaded autopilot (position -> velocity -> attitude -> body rate), quad-X mixer with yaw-first desaturation and battery compensation, land detector |
| `pi_drone.navigation` | `Estimator` interface; INS with a Mahony attitude filter and per-axis Kalman filters fusing accelerometer, GPS, barometer and lidar; drag-based velocity aiding while GPS is lost; truth estimator |
| `pi_drone.autonomy` | Missions (JSON), behaviors (takeoff, goto, loiter, yaw, land, RTL), track-following guidance, survey and orbit planners, `MissionExecutive` with terrain climb and energy-aware return, perception modules, plugin registry |
| `pi_drone.safety` | Failsafe monitor (battery, geofence, max altitude, GPS/RC/sensor loss, attitude kill, mission timeout) and watchdog |
| `pi_drone.telemetry` | Telemetry recorder (CSV / JSON Lines) and event log |
| `pi_drone.comms` | Newline-delimited JSON ground-station protocol with CRC framing |
| `pi_drone.runtime` | Flight mode state machine, `Vehicle` main loop (the on-Pi code), `Simulation` harness, CLI |

Frames: local NED world frame (z down, origin at home on the ground), FRD body
frame. Physics runs at `sim_dt` (200 Hz default), the flight loop at
`control.rate_hz` (100 Hz), GPS at 5 Hz.

Flight modes: `boot -> idle -> armed -> mission | manual | hold`, with `rtl`,
`land` and `abort` (motor kill) reachable from flight. After touchdown the
vehicle returns to `armed` and auto-disarms.

## Extension points

* **Autonomy policy**: subclass `pi_drone.autonomy.interfaces.AutonomyPolicy`
  (`decide(context) -> Setpoint`, `status()`), then register it:

  ```python
  from pi_drone.autonomy import plugins

  @plugins.register_policy("my_planner")
  def build(mission, **kwargs):
      return MyPlanner(mission)
  ```

  Select it with `python -m pi_drone simulate --policy my_planner`.
* **Perception**: subclass `PerceptionModule` (`process(sensors, nav) -> Perception`),
  register with `plugins.register_perception`, combine with `CompositePerception`.
  The hazard `terrain_close` already makes the executive climb.
* **Navigation**: implement `pi_drone.navigation.Estimator` and pass
  `estimator_factory=` to `Simulation`.
* **Failsafe rules**: `SafetyMonitor.add_rule(fn)`.
* **Real hardware**: implement the HAL interfaces (see `pi_drone/hal/pi/drivers.py`)
  and build a `DeviceRegistry` from them; `Vehicle` does not know whether devices are real.
* **Fault scenarios**: `Simulation.faults.add(device, kind, start, end, magnitude)`
  with kinds `dropout`, `stuck`, `bias`, `noise`, `dead`, `degraded`, `jump`.

Every module uses classical estimation and control algorithms (complementary and Kalman filtering, PID, geometric guidance).

## License

MIT. See [LICENSE](LICENSE).
