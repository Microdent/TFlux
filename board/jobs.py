"""Job running for the board experiments: one process per job, timeouts, resume, temperature guard.

``JobRunner.run(key, command, out, log)`` runs one command in the repository root and returns a
record:
- returncode;
- wall_seconds;
- timeout, if the job ran out of time.

Resume. With ``resume``, a job is not run again if its ``out/result.json`` says ``complete``. An
incomplete output directory is renamed ``<out>.failed<n>`` before the job runs again.

Scratch. With a scratch root, the command gets ``--scratch DIR`` for its large working files. DIR is
removed when the job succeeds.

Temperature guard. ``guarded`` samples the card's sensors once a second into a log. At the
temperature or power limit, or when the sensors can no longer be read, it stops the running jobs
(SIGTERM) and every later one. If they cannot be read at the start, nothing runs. A script that the
sensors stopped ends with exit status STOPPED_BY_SENSORS.
``add_run_options`` gives a script the options for the limits, the booking's end and resuming.

Threads. ``in_threads`` runs a function for several engines at once and passes an exception of any
of them on to the caller, so that a script does not end as if its jobs had run.

Booking's end. ``--stop-at`` takes a local date and time, YYYY-MM-DDTHH:MM, or HH:MM for the next
such time. run.sh turns HH:MM into a date and time once (``python3 board/jobs.py HH:MM``), so that
the scripts of one command, which start one after the other, stop at the same moment.

Programs. A region is compiled once: its program goes to the program directory (--programs, a
directory per build of tflux), and every later job that runs the region, in this command or a later
one, loads it from there. ``compile_programs`` compiles the programs of a script's jobs before the
card runs them: every job runs once without the card, many at a time, so that the card's runs only
load programs. The runners keep the directory in the environment variable TFLUX_PROGRAMS.

Without a card (--no-card), the runners compile and allocate only, and there is no guard.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = [sys.executable, str(ROOT / "board/run.py")]
TEMPERATURE_LIMIT = 105.0  # degrees C, the card's Device sensor; the firmware's fatal level
POWER_LIMIT = 250.0  # W, the whole card
STOPPED_BY_SENSORS = 3  # exit status
COMPILE_MEMORY = (
    10 << 30
)  # bytes that the compilation of one job takes at most (largest seen: 9 GiB)
MEMORY_RESERVE = 16 << 30  # bytes of available memory that the compilations leave free


def next_time(text):
    """The end of a booking in seconds since the epoch: a local date and time YYYY-MM-DDTHH:MM, or
    the next local time HH:MM."""
    if "T" in text:
        return time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M"))
    hour, minute = map(int, text.split(":"))
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"no time of day: {text}")
    now = time.localtime()
    day = (now.tm_year, now.tm_mon, now.tm_mday)
    today = time.mktime((*day, hour, minute, 0, 0, 0, -1))
    return (
        today
        if today > time.time()
        else time.mktime((*day[:2], day[2] + 1, hour, minute, 0, 0, 0, -1))
    )


def in_threads(function, items):
    """Call function(item) for all items at the same time, one thread each, and wait for them. An
    exception in any of them is raised here, after all have ended."""
    errors = []

    def call(item):
        try:
            function(item)
        except BaseException as error:  # passed on to the caller below
            errors.append(error)

    threads = [threading.Thread(target=call, args=(item,)) for item in items]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def time_is_up(args):
    return args.stop_at is not None and time.time() >= args.stop_at


def add_only(parser):
    parser.add_argument("--only", metavar="PATH,...", help="only these paths of the set")


def selected(index, args):
    """The paths to run, in the order of index.json: those of --only, or all."""
    names = args.only.split(",") if args.only else list(index)
    unknown = [name for name in names if name not in index]
    if unknown:
        sys.exit(f"not in this workload set: {', '.join(unknown)}. It has {', '.join(index)}.")
    return [name for name in index if name in names]


def add_run_options(parser, timeout):
    """The options that all measurement scripts share. ``timeout`` is the default per job."""
    parser.add_argument(
        "--timeout", type=float, default=timeout, help="seconds per job (default %(default)g)"
    )
    parser.add_argument(
        "--stop-at",
        type=next_time,
        metavar="HH:MM",
        help="start nothing after this local time (or YYYY-MM-DDTHH:MM)",
    )
    parser.add_argument(
        "--temperature-limit",
        type=float,
        default=TEMPERATURE_LIMIT,
        help="stop at this Device temperature in degrees C (default %(default)g)",
    )
    parser.add_argument(
        "--power-limit",
        type=float,
        default=POWER_LIMIT,
        help="stop at this card power in W (default %(default)g)",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path("/tmp/tflux-scratch"),
        help="local directory for recordings and working files (default %(default)s)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="keep the finished jobs of OUT and run the others"
    )
    parser.add_argument(
        "--programs",
        type=Path,
        help="directory of the compiled programs (default: SCRATCH/programs)",
    )
    parser.add_argument(
        "--compile-jobs",
        type=int,
        help="compilations at a time (default: the host's cores, as far as its memory allows)",
    )


def programs_directory(args):
    """The program directory of this build of tflux: compiled programs depend on the build."""
    build = hashlib.sha256((ROOT / "tflux/MODULES.json").read_bytes()).hexdigest()[:16]
    return (args.programs or args.scratch / "programs") / build


def available_memory():
    """MemAvailable of /proc/meminfo in bytes, or None."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


class MemoryGate:
    """Memory for the compilations that run at a time: one takes its share before it starts and
    gives it back at its end. A share above the whole amount takes all of it."""

    def __init__(self, total):
        self.total = self.free = total
        self.condition = threading.Condition()

    def take(self, size):
        size = min(size, self.total)
        with self.condition:
            self.condition.wait_for(lambda: self.free >= size)
            self.free -= size
        return size

    def give(self, size):
        with self.condition:
            self.free += size
            self.condition.notify_all()


def compiled_out(args, key):
    """Where the run of a job without the card, which compiled its programs, leaves its result."""
    return programs_directory(args) / "jobs" / "-".join(map(str, key)).replace("/", "-")


def compile_programs(args, jobs, first=()):
    """Compile the programs of ``jobs`` before the card runs them; returns a record for the summary.

    ``jobs`` is a list of (key, command): the command of a job with ``compiled_out(args, key)`` as
    its output directory. Every command runs once with --dry: up to --compile-jobs at a time (by
    default as many as the host has cores), as long as COMPILE_MEMORY for each fits in the
    available memory less MEMORY_RESERVE. The keys in ``first``, whose compilations take longest,
    start first. A job that was compiled before by this build is not run again. A job whose
    compilation failed compiles on the card."""
    from concurrent.futures import ThreadPoolExecutor

    directory = programs_directory(args)
    runner = JobRunner(
        args.timeout, resume=True, scratch_root=args.scratch / "compile", programs=directory
    )
    # One thread per compilation: they already run side by side.
    runner.env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    workers = args.compile_jobs or os.cpu_count() or 1
    gate = MemoryGate(max(COMPILE_MEMORY, (available_memory() or 0) - MEMORY_RESERVE))
    first = set(first)
    print(
        f"{time.strftime('%H:%M:%S')} compiling the programs of {len(jobs)} jobs, up to {workers} "
        f"at a time within {gate.total / 2**30:.0f} GiB of memory (programs in {directory})",
        flush=True,
    )
    begun, records = time.time(), {}

    def one(job):
        key, command = job
        if time_is_up(args) or runner.stop.is_set():
            return
        share = gate.take(COMPILE_MEMORY)
        try:
            out = compiled_out(args, key)
            records[key] = runner.run(
                ("compile", *key), list(command) + ["--dry"], out, out.with_name(out.name + ".log")
            )
        finally:
            gate.give(share)

    try:
        with ThreadPoolExecutor(workers) as pool:
            list(
                pool.map(
                    one, [j for j in jobs if j[0] in first] + [j for j in jobs if j[0] not in first]
                )
            )
    except BaseException:
        runner.halt("interrupted")
        raise
    failed = ["-".join(map(str, key)) for key, r in records.items() if r.get("returncode") != 0]
    record = dict(
        jobs=len(jobs),
        compiled=sum(1 for r in records.values() if not r.get("resumed")),
        failed=failed,
        parallel=workers,
        wall_seconds=round(time.time() - begun, 1),
    )
    print(
        f"{time.strftime('%H:%M:%S')} compiled in {record['wall_seconds'] / 60:.1f} min"
        + (
            f"; {len(failed)} failed and compile on the card: {', '.join(failed)}" if failed else ""
        ),
        flush=True,
    )
    return record


def regions_compiled(result):
    """The regions that a job compiled itself instead of loading them (from its result.json)."""
    preparation = result.get("preparation") or []
    if isinstance(preparation, dict):
        preparation = [preparation]
    return sum(p.get("misses", 0) for p in preparation)


def add_no_card(parser):
    parser.add_argument(
        "--no-card",
        action="store_true",
        help="compile and allocate only, for a check on a host without a card; measures nothing",
    )


def earlier_summary(args):
    """The summary.json that --resume continues, or None. A run without a card is never mixed with
    measurements."""
    file = args.out / "summary.json"
    if not args.resume or not file.exists():
        return None
    summary = json.loads(file.read_text())
    if summary["card"] == getattr(args, "no_card", False):
        sys.exit(f"{args.out} holds a run {'with' if summary['card'] else 'without'} a card")
    sha = summary.get("pdi_sha256")
    if sha and sha != json.loads((args.bitstream / "image.json").read_text())["pdi"]["sha256"]:
        sys.exit(f"{args.out} holds results from another bitstream. Use a new results directory.")
    return summary


class JobRunner:
    def __init__(self, timeout, resume=False, scratch_root=None, programs=None):
        self.timeout, self.resume = timeout, resume
        self.scratch_root = None if scratch_root is None else Path(scratch_root)
        self.stop = threading.Event()
        self.reason = None
        self._lock = threading.Lock()
        self._running = {}
        # DMA transfers in 1 MiB chunks: the size every board measurement of the paper used.
        self.env = dict(os.environ, TFLUX_DMA_CHUNK=os.environ.get("TFLUX_DMA_CHUNK", "1048576"))
        if programs is not None:
            self.env["TFLUX_PROGRAMS"] = str(programs)

    def halt(self, reason):
        """Stop every running job and start no more."""
        self.reason = self.reason or reason
        self.stop.set()
        with self._lock:
            processes = list(self._running.values())
        for process in processes:
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    @staticmethod
    def done(out):
        """An earlier job's result if it completed (result.json says ``complete``), else None."""
        result = Path(out) / "result.json"
        try:
            data = json.loads(result.read_text())
        except (OSError, ValueError):
            return None
        return data if data.get("complete") else None

    def run(self, key, command, out, log):
        """Run ``command`` with its output in ``log`` and its result in ``out/result.json``; returns
        the job record."""
        out, log = Path(out), Path(log)
        scratch = None
        if self.scratch_root is not None:
            scratch = self.scratch_root / "-".join(
                map(str, key if isinstance(key, tuple) else (key,))
            ).replace("/", "-")
            command = list(command) + ["--scratch", str(scratch)]
        record = dict(argv=list(map(str, command)))
        if self.resume and self.done(out) is not None:
            return dict(record, returncode=0, resumed=True)
        if self.stop.is_set():
            return dict(record, returncode=None, skipped=True)
        if out.exists():
            n = 1
            while out.with_name(f"{out.name}.failed{n}").exists():
                n += 1
            out.rename(out.with_name(f"{out.name}.failed{n}"))
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
            scratch.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        begun = time.time()
        with log.open("w") as stream:
            process = subprocess.Popen(
                list(map(str, command)),
                cwd=ROOT,
                env=self.env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        with self._lock:
            self._running[key] = process
        if self.stop.is_set():
            process.terminate()
        try:
            process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            record["timeout"] = True
        finally:
            with self._lock:
                self._running.pop(key, None)
        record.update(returncode=process.returncode, wall_seconds=round(time.time() - begun, 1))
        if scratch is not None and process.returncode == 0:
            shutil.rmtree(scratch, ignore_errors=True)
        return record


class guarded:
    """Context manager: logs the card's sensors to ``log`` and calls ``runner.halt`` at a limit.

    The card does not run unwatched: without a temperature and a power reading, entering it ends the
    script. With ``card`` false it does nothing."""

    def __init__(self, runner, log, temperature_limit, power_limit, card=True):
        from tflux.device.sensors import Monitor

        self.runner, self.limit = runner, temperature_limit
        self.monitor = None
        if card:
            self.monitor = Monitor(
                period=1.0,
                limit=temperature_limit,
                power_limit=power_limit,
                log=log,
                on_trip=lambda why: runner.halt(f"limit: {why}"),
            )

    def readable(self):
        return any(
            reading.get("temp", {}).get("Device") is not None
            and reading.get("power", {}).get("Total_Power") is not None
            for _, reading in list(self.monitor.rows)
        )

    def __enter__(self):
        if self.monitor:
            self.monitor.start()
            deadline = time.time() + 5
            while not self.readable() and time.time() < deadline:
                time.sleep(0.1)
            if not self.readable():
                self.monitor.stop()
                print(
                    "The card's temperature and power cannot be read, so nothing was started. "
                    "Load the bitstream and insert the drivers first (board/README.md, Card setup).",
                    file=sys.stderr,
                )
                sys.exit(STOPPED_BY_SENSORS)
            self.check_power_inputs()
        return self

    def check_power_inputs(self):
        """Ends the script if one of the card's two auxiliary 12 V inputs carries no current while
        the other does: a cable is missing or unpowered. Under full load the card needs both."""
        reading = next(r for _, r in reversed(list(self.monitor.rows)) if r.get("power"))
        current = reading.get("curr") or {}
        inputs = [current.get(name) for name in ("12V_AUX1", "12V_AUX2")]
        if None not in inputs and min(inputs) < 0.3 and max(inputs) > 1.0:
            self.monitor.stop()
            print(
                f"One of the card's two auxiliary 12 V power inputs carries no current (12V_AUX1 "
                f"{inputs[0]:.2f} A, 12V_AUX2 {inputs[1]:.2f} A), so nothing was started. Check that "
                "both power cables of the card are plugged in and powered: under full load the card "
                "needs both, and with one our card dropped off PCIe.",
                file=sys.stderr,
            )
            sys.exit(STOPPED_BY_SENSORS)

    def __exit__(self, *_):
        if self.monitor:
            self.monitor.stop()

    def record(self):
        if not self.monitor:
            return None
        return dict(
            tripped=self.monitor.tripped,
            temperature_limit_c=self.limit,
            error=self.monitor.error,
            device_c=self.monitor.average("temp", "Device", 0, 1e12),
            power_w=self.monitor.average("power", "Total_Power", 0, 1e12),
        )


if __name__ == "__main__":
    # run.sh: the date and time of --stop-at HH:MM, the same for all scripts of a command.
    try:
        print(time.strftime("%Y-%m-%dT%H:%M", time.localtime(next_time(sys.argv[1]))))
    except ValueError:
        sys.exit(f"--stop-at takes HH:MM or YYYY-MM-DDTHH:MM, not {sys.argv[1]!r}")
