"""Command line entry point: ``pi-drone simulate --mission mission.json``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pi_drone.autonomy import plugins
from pi_drone.autonomy.mission import Mission, MissionError, box_mission
from pi_drone.config import ConfigError, DroneConfig, load
from pi_drone.runtime.simulation import Simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pi-drone", description="Simulated Raspberry Pi quadcopter")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="fly a mission in simulation")
    sim.add_argument("--config", type=Path, help="vehicle config JSON")
    sim.add_argument("--mission", type=Path, help="mission JSON (default: built-in box)")
    sim.add_argument("--policy", default="executive", help="autonomy policy plugin name")
    sim.add_argument("--timeout", type=float, default=600.0)
    sim.add_argument("--truth-nav", action="store_true", help="use ground-truth navigation")
    sim.add_argument("--csv", type=Path, help="write telemetry CSV")
    sim.add_argument("--jsonl", type=Path, help="write telemetry JSON Lines")
    sim.add_argument("--wind", type=float, nargs=2, metavar=("N", "E"), help="steady wind in m/s")
    sim.add_argument("--gust", type=float, default=0.0, help="gust standard deviation in m/s")
    sim.add_argument("--battery", type=float, default=1.0, help="initial state of charge (0-1)")
    sim.add_argument("--gps-loss-at", type=float, help="lose GPS at this time (s)")
    sim.add_argument("--motor-loss", metavar="NAME@T[:FRACTION]", help="degrade a motor, e.g. front_left@20:0.3")

    show = sub.add_parser("show-config", help="print the effective config")
    show.add_argument("--config", type=Path)

    plan = sub.add_parser("plan", help="print mission statistics and check limits")
    plan.add_argument("mission", type=Path)
    plan.add_argument("--config", type=Path)

    sub.add_parser("plugins", help="list available autonomy plugins")
    return parser


def _load_config(path: Path | None) -> DroneConfig:
    return load(path) if path else DroneConfig()


def _parse_motor_loss(spec: str) -> tuple[str, float, float]:
    try:
        name, rest = spec.split("@", 1)
        when, _, fraction = rest.partition(":")
        return name, float(when), float(fraction) if fraction else 1.0
    except ValueError as exc:
        raise ConfigError(f"bad --motor-loss value {spec!r}") from exc


def cmd_simulate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    if args.wind:
        config.environment.wind_ned = (args.wind[0], args.wind[1], 0.0)
    config.environment.gust_std_mps = args.gust
    mission = Mission.load(args.mission) if args.mission else box_mission()
    policy = plugins.create_policy(args.policy, mission)
    kwargs = {"config": config, "policy": policy, "initial_soc": args.battery}
    sim = Simulation.with_truth_navigation(**kwargs) if args.truth_nav else Simulation(**kwargs)  # type: ignore[arg-type]
    if args.gps_loss_at is not None:
        sim.faults.add("gps", "dropout", args.gps_loss_at)
    if args.motor_loss:
        name, when, fraction = _parse_motor_loss(args.motor_loss)
        if fraction >= 1.0:
            sim.faults.add(name, "dead", when)
        else:
            sim.faults.add(name, "degraded", when, magnitude=fraction)
    result = sim.run_mission(args.timeout)
    if args.csv:
        sim.vehicle.telemetry.write_csv(args.csv)
    if args.jsonl:
        sim.vehicle.telemetry.write_jsonl(args.jsonl)
    report = {
        "final_mode": result.final_mode.value,
        "duration_s": round(result.duration, 2),
        "mission_complete": result.mission_complete,
        "mission_failed": result.mission_failed,
        "crashed": result.crashed,
        "landed": result.landed,
        "distance_from_home_m": round(result.distance_from_home_m, 2),
        "summary": {k: round(v, 3) for k, v in result.summary.items()},
        "events": [f"{e.timestamp:7.2f} [{e.source}] {e.message}" for e in sim.vehicle.events.events],
    }
    print(json.dumps(report, indent=2))
    return 0 if result.mission_complete and not result.crashed else 1


def cmd_show_config(args: argparse.Namespace) -> int:
    print(_load_config(args.config).to_json())
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    mission = Mission.load(args.mission)
    expanded = mission.expand()
    problems = mission.validate_against(config.safety.max_altitude_m, config.safety.geofence_radius_m)
    print(json.dumps({
        "name": mission.name,
        "tasks": len(mission),
        "expanded_tasks": len(expanded),
        "waypoints": len(mission.waypoints()),
        "distance_m": round(mission.estimated_distance(), 1),
        "duration_s": round(mission.estimated_duration(), 1),
        "problems": problems,
    }, indent=2))
    return 1 if problems else 0


def cmd_plugins(args: argparse.Namespace) -> int:
    print(json.dumps({"policies": plugins.available_policies(), "perception": plugins.available_perception()}, indent=2))
    return 0


COMMANDS = {
    "simulate": cmd_simulate,
    "show-config": cmd_show_config,
    "plan": cmd_plan,
    "plugins": cmd_plugins,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, MissionError, plugins.PluginError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
