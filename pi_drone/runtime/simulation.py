"""Simulation harness: wires the world, mock devices and flight software."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from pi_drone.autonomy.executive import MissionExecutive
from pi_drone.autonomy.interfaces import AutonomyPolicy, CompositePerception, PerceptionModule
from pi_drone.autonomy.mission import Mission
from pi_drone.autonomy.perception import GeofencePerception, TerrainPerception
from pi_drone.config import DroneConfig
from pi_drone.hal.mock.devices import (
    MockBarometer,
    MockBatteryMonitor,
    MockGps,
    MockImu,
    MockMagnetometer,
    MockMotor,
    MockRangefinder,
    MockRcReceiver,
)
from pi_drone.hal.mock.faults import FaultInjector
from pi_drone.hal.registry import DeviceRegistry
from pi_drone.navigation.estimator import Estimator, TruthEstimator
from pi_drone.runtime.vehicle import TickResult, Vehicle
from pi_drone.sim.environment import Environment, Terrain
from pi_drone.sim.world import World
from pi_drone.types import FlightMode, Severity

M = FlightMode


@dataclass
class SimulationResult:
    duration: float
    final_mode: FlightMode
    ticks: int
    summary: dict[str, float] = field(default_factory=dict)
    mission_complete: bool = False
    mission_failed: bool = False
    crashed: bool = False
    landed: bool = True
    distance_from_home_m: float = 0.0


def build_devices(world: World, config: DroneConfig, faults: FaultInjector, rng: np.random.Generator) -> DeviceRegistry:
    registry = DeviceRegistry()
    for motor in config.motors:
        registry.add(MockMotor(motor.name, motor.channel, world))
    registry.add(MockImu("imu", world, config.noise, rng, faults))
    registry.add(MockMagnetometer("mag", world, config.noise, rng, faults))
    registry.add(MockBarometer("baro", world, config.noise, rng, faults))
    registry.add(MockGps("gps", world, config.noise, rng, faults))
    registry.add(MockBatteryMonitor("battery", world, faults))
    registry.add(MockRangefinder("rangefinder", world, config.noise, rng, faults))
    registry.add(MockRcReceiver("rc", world, faults))
    return registry


def default_perception(config: DroneConfig) -> PerceptionModule:
    return CompositePerception([TerrainPerception(), GeofencePerception(config.safety.geofence_radius_m)])


class Simulation:
    def __init__(
        self,
        config: DroneConfig | None = None,
        mission: Mission | None = None,
        policy: AutonomyPolicy | None = None,
        perception: PerceptionModule | None = None,
        estimator_factory: Callable[[World, DroneConfig], Estimator] | None = None,
        terrain: Terrain | None = None,
        initial_soc: float = 1.0,
    ) -> None:
        self.config = config or DroneConfig()
        self.environment = Environment(self.config.environment, terrain)
        self.faults = FaultInjector()
        self.world = World(self.config, self.environment, self.faults, initial_soc)
        self.rng = np.random.default_rng(self.config.environment.seed)
        self.devices = build_devices(self.world, self.config, self.faults, self.rng)
        if policy is None and mission is not None:
            policy = MissionExecutive(mission, rtl_altitude=self.config.safety.rtl_altitude_m, land_speed=self.config.safety.land_speed_mps)
        estimator = estimator_factory(self.world, self.config) if estimator_factory else None
        self.vehicle = Vehicle(self.config, self.devices, self.world.now, estimator, perception or default_perception(self.config), policy)
        self.vehicle.truth_hook = self.world.true_pose
        self.control_period = 1.0 / self.config.control.rate_hz
        self.ticks = 0
        self._next_control = 0.0
        self.tick_callbacks: list[Callable[[TickResult], None]] = []

    @classmethod
    def with_truth_navigation(cls, **kwargs: object) -> "Simulation":
        return cls(estimator_factory=lambda world, cfg: TruthEstimator(world), **kwargs)  # type: ignore[arg-type]

    @property
    def rc(self) -> MockRcReceiver:
        return self.devices.get("rc")  # type: ignore[return-value]

    def boot(self, settle_s: float = 1.0) -> list[str]:
        """Open devices and let the estimator converge on the ground."""
        failed = self.vehicle.boot()
        self.run(settle_s)
        return failed

    def step(self) -> TickResult | None:
        result = None
        if self.world.time + 1e-9 >= self._next_control:
            result = self.vehicle.tick(self.control_period)
            self.ticks += 1
            self._next_control += self.control_period
            for callback in self.tick_callbacks:
                callback(result)
        self.world.step(self.config.sim_dt)
        return result

    def run(self, duration: float, until: Callable[["Simulation"], bool] | None = None) -> SimulationResult:
        start = self.world.time
        steps = int(round(duration / self.config.sim_dt))
        for _ in range(steps):
            self.step()
            if self.world.crashed:
                self.vehicle.events.log(self.world.time, "sim", "vehicle crashed", Severity.FATAL, impact_mps=self.world.max_impact_speed)
                break
            if until is not None and until(self):
                break
        status = self.vehicle.policy.status() if self.vehicle.policy else None
        pose = self.world.true_pose()
        return SimulationResult(
            self.world.time - start,
            self.vehicle.mode,
            self.ticks,
            self.vehicle.telemetry.summary(),
            bool(status and status.complete),
            bool(status and status.failed),
            self.world.crashed,
            self.world.on_ground,
            float(np.hypot(pose.x, pose.y)),
        )

    def run_mission(self, timeout: float = 600.0) -> SimulationResult:
        if self.vehicle.mode is M.BOOT:
            self.boot()
        if not self.vehicle.arm():
            raise RuntimeError(f"vehicle refused to arm: {self.vehicle.modes.blocked_reason(M.ARMED)}")
        if not self.vehicle.start_mission():
            raise RuntimeError("vehicle refused to start mission")

        def finished(sim: "Simulation") -> bool:
            mode = sim.vehicle.mode
            if mode in (M.IDLE, M.ABORT):
                return True
            if mode is M.HOLD and sim.vehicle.policy is not None and sim.vehicle.policy.status().complete:
                return True
            return mode is M.ARMED and sim.vehicle.landed and sim.vehicle.modes.time_in_mode(sim.world.time) > 0.5

        return self.run(timeout, until=finished)
