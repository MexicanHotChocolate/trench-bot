"""Solana Trench Bot supervisor.

Creates the shared-memory bus (and owns it for the whole run - on Windows a segment lives only
while a handle is open), starts one OS process per role pinned to a CCD, restarts crashed or hung
processes with backoff, and shows the dashboard.

    python main.py                      # full multi-process run with dashboard
    python main.py --single-process     # every service in one process (debugging)
    python main.py --no-ui --duration 600

Roles: market (feeds + universe), math0..N (features + signals), engine (paper execution),
trainer (ledger, tournament, gate, evolution). Everything is paper trading.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy, for all processes: threads slow down matrices as small as ours and reserve 440 MB in each

import psutil

from config import PUBLIC_MAINNET_RPC, ConfigError, Settings, get_settings
from execution.parity_executor import TradingEngine
from ipc import quick_settings as quick
from ipc.bus import Bus, BusLayout, create_layout, layout_to_dict
from ipc.status_file import RUNTIME_FILE, STOP_FLAG, read_json
from ipc.cpu_topology import pin_current_process, plan_affinity
from logging_setup import setup_logging
from math_engine.worker import MathWorker
from rpc.budget import CreditBudget
from rpc.helius_client import SolanaRpc
from brain.hype import BrainService
from streams.universe import MarketService
from trainer.tournament import TrainerService

logger = logging.getLogger("trench.main")

RPC_SHARE = {"market": 0.5, "engine": 0.4, "trainer": 0.1}  # of HELIUS_RPS; math workers never call RPC
HUNG_AFTER_S = 90.0
SLEPT_S = 30.0  # the supervisor looks every second: a longer gap means that the whole PC stood still
CRASH_COOLDOWN_S = 1800  # a role that keeps crashing is paused, then retried (multi-week unattended runs)


def _rpc(settings: Settings, bus: Bus, role: str) -> SolanaRpc:
    budget = CreditBudget(settings.helius_daily_credit_budget, role=role, counters=bus.counters)
    return SolanaRpc(
        settings.rpc_url,
        budget=budget,
        rps=max(1.0, settings.helius_rps * RPC_SHARE.get(role, 0.1)),
        fallback_url=PUBLIC_MAINNET_RPC if settings.has_helius else None,  # self-healing: survive a Helius outage
    )


async def _serve(role: str, index: int, settings: Settings, bus: Bus) -> None:
    if role == "market":
        rpc = _rpc(settings, bus, role)
        market = MarketService(settings, bus, rpc)
        try:
            await market.run()
        finally:
            await market.aclose()
            await rpc.aclose()
    elif role.startswith("math"):
        await MathWorker(settings, bus, index).run()
    elif role == "engine":
        rpc = _rpc(settings, bus, role)
        try:
            await TradingEngine(settings, bus, rpc).run()
        finally:
            await rpc.aclose()
    elif role == "brain":
        await BrainService(settings, bus).run()
    elif role == "trainer":
        rpc = _rpc(settings, bus, role)
        trainer = TrainerService(settings, bus, rpc=rpc)
        try:
            await trainer.run()
        finally:
            await trainer.aclose()
            await rpc.aclose()
    else:
        raise ValueError(f"unknown role {role}")


def _die_with_parent(parent_pid: int) -> None:
    """A child must never outlive its supervisor: an orphaned engine or trainer would keep trading and writing the ledger
    next to the next run's processes. Checked every 3 s; exits hard so no half-finished cleanup can hang."""
    import threading

    def watch() -> None:
        while True:
            time.sleep(3)
            if not psutil.pid_exists(parent_pid):
                logging.getLogger("trench.main").warning("supervisor %d is gone; exiting so no orphan keeps running", parent_pid)
                logging.shutdown()
                os._exit(0)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def _lower_priority() -> None:
    """Run below normal CPU priority, so a game or anything else in the foreground always wins the CPU."""
    try:
        import psutil

        proc = psutil.Process()
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
    except Exception:
        pass


def _child(role: str, index: int, layout: BusLayout, cpus: list[int], log_level: str, parent_pid: int = 0) -> None:
    """Entry point of every child process (top-level so Windows 'spawn' can import it)."""
    setup_logging(role, log_level)
    _lower_priority()
    if parent_pid:
        _die_with_parent(parent_pid)
    pin_current_process(cpus)
    settings = get_settings()
    bus = Bus.attach(layout)
    try:
        asyncio.run(_serve(role, index, settings, bus))
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.getLogger("trench.main").exception("%s crashed", role)
        raise
    finally:
        bus.close()


@dataclass(slots=True)
class _Managed:
    role: str
    index: int
    cpus: list[int]
    process: mp.Process | None = None
    restarts: list[float] = field(default_factory=list)
    next_start: float = 0.0
    gave_up: bool = False


def stay_awake(on: bool) -> None:
    """Windows goes to sleep when nobody touches the PC, and then the bot stops. This asks it not to, for as long as this process lives. No setting of the PC
    is changed, the screen may still go dark, and closing a laptop's lid still wins."""
    if sys.platform == "win32":
        import ctypes

        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system_required if on else 0))


def wants_awake() -> bool:
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return bool(quick.load()["stay_awake"]) and not (battery and battery.power_plugged is False)  # never drain a battery


class Supervisor:
    def __init__(self, layout: BusLayout, bus: Bus, log_level: str) -> None:
        self.layout = layout
        self.bus = bus
        self.log_level = log_level
        self.ctx = mp.get_context("spawn")
        roles = ["market", *(f"math{i}" for i in range(layout.n_math)), "engine", "trainer", "brain"]
        plan = plan_affinity(["ingest", "math", "exec", "brain", "tournament", "ui"])
        cpu_for = {"market": plan["ingest"], "engine": plan["exec"], "trainer": plan["tournament"], "brain": plan["brain"]}
        self._checked, self._woke, self._awake = 0.0, 0.0, None
        self.managed = [_Managed(role, int(role[4:]) if role.startswith("math") else 0, cpu_for.get(role, plan["math"])) for role in roles]

    def _start(self, item: _Managed) -> None:
        item.process = self.ctx.Process(
            target=_child, args=(item.role, item.index, self.layout, item.cpus, self.log_level, os.getpid()), name=item.role, daemon=False
        )
        item.process.start()
        logger.info("started %s (pid %s) on CPUs %s", item.role, item.process.pid, item.cpus)

    def start_all(self) -> None:
        for item in self.managed:
            self._start(item)

    def check(self) -> None:
        now = time.time()
        if self._checked and now - self._checked > SLEPT_S:
            logger.warning("this PC slept for %.0f minutes; the bot goes on", (now - self._checked) / 60)
            self._woke = now  # nobody could give a sign of life meanwhile, that does not mean they hang
        if now - self._checked >= 1.0 and (awake := wants_awake()) != self._awake:
            self._awake = awake
            stay_awake(awake)
        self._checked = now
        beats = self.bus.counters.heartbeats()
        for item in self.managed:
            if item.gave_up:
                if now >= item.next_start:  # cooldown over (e.g. the internet came back): try again from scratch
                    logger.warning("retrying %s after its crash cooldown", item.role)
                    item.gave_up, item.restarts, item.next_start = False, [], 0.0
                    self._start(item)
                continue
            if item.process is None:
                continue
            alive = item.process.is_alive()
            beat_ns = beats.get(item.role, (0, 0, 0))[1]
            hung = alive and beat_ns and now - max(beat_ns / 1e9, self._woke) > HUNG_AFTER_S
            if hung:
                logger.error("%s stopped heartbeating for %.0fs; restarting it", item.role, now - beat_ns / 1e9)
                item.process.terminate()
                item.process.join(timeout=10)
                alive = False
            if alive:
                continue
            if item.next_start == 0.0:
                item.restarts = [t for t in item.restarts if now - t < 600] + [now]
                if len(item.restarts) > 6:
                    item.gave_up = True
                    item.next_start = now + CRASH_COOLDOWN_S
                    logger.critical("%s crashed %d times in 10 minutes; pausing it for %d minutes. See logs/%s.log",
                                    item.role, len(item.restarts), CRASH_COOLDOWN_S // 60, item.role)
                    continue
                item.next_start = now + min(60.0, 2.0 ** len(item.restarts))
                logger.warning("%s exited (code %s); restarting in %.0fs", item.role, item.process.exitcode, item.next_start - now)
            elif now >= item.next_start:
                item.next_start = 0.0
                self._start(item)

    def stop_all(self) -> None:
        for item in self.managed:
            if item.process is not None and item.process.is_alive():
                item.process.terminate()
        for item in self.managed:
            if item.process is not None:
                item.process.join(timeout=10)


async def _single_process(settings: Settings, bus: Bus, n_math: int, duration: float | None) -> None:
    market_rpc = _rpc(settings, bus, "market")
    engine_rpc = _rpc(settings, bus, "engine")
    market = MarketService(settings, bus, market_rpc)
    trainer = TrainerService(settings, bus)
    services = [market.run(), trainer.run(), *(MathWorker(settings, bus, i).run() for i in range(n_math)), TradingEngine(settings, bus, engine_rpc).run(),
                BrainService(settings, bus).run()]
    try:
        if duration:
            await asyncio.wait_for(asyncio.gather(*services), timeout=duration)
        else:
            await asyncio.gather(*services)
    except TimeoutError:
        logger.info("duration reached; stopping")
    finally:
        await market.aclose()
        await trainer.aclose()
        await market_rpc.aclose()
        await engine_rpc.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Solana Trench Bot")
    parser.add_argument("--single-process", action="store_true", help="run every service in one process (debugging)")
    parser.add_argument("--math-workers", type=int, default=4)  # 12-core CPU: four signal workers keep evaluation under a millisecond per coin
    parser.add_argument("--no-ui", action="store_true", help="plain log output instead of the dashboard")
    parser.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    args = parser.parse_args()
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    setup_logging("supervisor", settings.log_level, console=args.no_ui or args.single_process)
    running = running_supervisor()
    if running is not None:
        print(f"The bot is already running (pid {running}). Use the desktop app to stop it.", file=sys.stderr)
        return 3
    STOP_FLAG.unlink(missing_ok=True)
    layout = create_layout(args.math_workers)
    bus = Bus.create(layout)
    bus.counters.claim("supervisor")
    _write_runtime(layout, args)
    logger.info("mode=%s rpc=%s", settings.mode, "helius" if settings.has_helius else "public")
    if args.single_process:
        try:
            asyncio.run(_single_process(settings, bus, args.math_workers, args.duration))
        except KeyboardInterrupt:
            pass
        finally:
            RUNTIME_FILE.unlink(missing_ok=True)
            bus.close()
        return 0
    _lower_priority()  # the supervisor too (its children set their own as well)
    supervisor = Supervisor(layout, bus, settings.log_level)
    supervisor.start_all()
    started = time.time()

    def keep_running() -> bool:
        if STOP_FLAG.exists():
            logger.info("stop requested from the desktop app")
            STOP_FLAG.unlink(missing_ok=True)
            return False
        return args.duration is None or time.time() - started < args.duration

    try:
        if args.no_ui:
            while keep_running():
                supervisor.check()
                bus.counters.heartbeat("supervisor")
                time.sleep(1.0)
        else:
            from rich.live import Live

            from ui.dashboard import Dashboard

            dashboard = Dashboard(settings, bus)
            with Live(dashboard.render(), refresh_per_second=2, screen=False) as live:
                while keep_running():
                    supervisor.check()
                    bus.counters.heartbeat("supervisor")
                    time.sleep(0.5)
                    with contextlib.suppress(Exception):
                        live.update(dashboard.render())
    except KeyboardInterrupt:
        logger.info("stopping (Ctrl+C)")
    finally:
        supervisor.stop_all()
        RUNTIME_FILE.unlink(missing_ok=True)
        bus.close()
    return 0


def running_supervisor() -> int | None:
    """PID of a live supervisor from data/runtime.json, or None (stale files are ignored)."""
    runtime = read_json(RUNTIME_FILE)
    if not runtime:
        return None
    pid = int(runtime.get("pid", 0))
    if pid and pid != os.getpid() and psutil.pid_exists(pid):
        try:
            if "python" in psutil.Process(pid).name().lower():
                return pid
        except psutil.Error:
            return None
    return None


def _write_runtime(layout: BusLayout, args: argparse.Namespace) -> None:
    payload = {"pid": os.getpid(), "started": time.time(), "single_process": bool(args.single_process),
               "math_workers": layout.n_math, "layout": layout_to_dict(layout)}
    tmp = RUNTIME_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, RUNTIME_FILE)


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
