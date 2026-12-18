#!/usr/bin/env python3
"""Mechanism ablation on the card: every variant on the four representative paths.

    python3 board/measure_ablation.py BITSTREAM_DIR OUT [--engines 0,1,2,3,4,5]
        [--only VARIANT:PATH,...] [--repeat 1] [--timeout 6000] [--stop-at HH:MM] [--resume]
        [--no-card] [--programs DIR] [--compile-jobs N]

**What runs.** For every (variant, path) pair, `board/run.py ablation` runs the complete slice 0 of
the path on every engine at the same time (--engines selects fewer). The next pair starts when all
engines have ended.

**Variants**, all on the same bitstream:
- tflux: the full design;
- stepwise: region-resident streaming (RRS) replaced by step-by-step execution;
- tar: tensor address remapping (TAR) replaced by explicit permutation;
- fixed: gate-stationary DSP cascades (GSDC) replaced by fixed GU grouping (B_N = B_K = 1);
- caat: the contraction-at-a-time baseline, with neither RRS nor GSDC.

**Paths:** path 1 of each circuit of workloads/main, called m10, m12, m20 and zcz here.

**Compilation.** The programs of all pairs and engines are compiled on the host first, many at a
time (board/jobs.py, compile_programs); the card's runs load them.

**Order.** Cheap and important pairs come first: all variants of m10, then tflux/tar/fixed of the
other paths, then stepwise/caat.

**Output.**
- OUT/<variant>-<path>/e<k>/result.json: one engine's run, with the cycles of every region.
- OUT/summary.json, per pair and engine:
  - the device time (engine cycles over the engine clock);
  - whether the slice value equals the variant's FP32 reference.
- OUT/summary.json, per pair:
  - the card time per slice, 1 / sum over the engines of 1 / (engine time);
  - its ratio to the tflux variant of the same path.

The exit status is 0 if every run passed, 3 if the sensors stopped the run, else 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board.jobs import (  # noqa: E402
    RUN,
    STOPPED_BY_SENSORS,
    JobRunner,
    add_no_card,
    add_run_options,
    compile_programs,
    compiled_out,
    earlier_summary,
    guarded,
    in_threads,
    programs_directory,
    time_is_up,
)

VARIANTS = ("tflux", "tar", "fixed", "stepwise", "caat")
ORDER = (
    [(v, "m10") for v in VARIANTS]
    + [(v, p) for p in ("m20", "m12", "zcz") for v in ("tflux", "tar", "fixed")]
    + [(v, p) for p in ("m20", "m12", "zcz") for v in ("stepwise", "caat")]
)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bitstream", type=Path, help="bitstream directory (bitstream/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--engines", help="engines, comma-separated (default: all)")
    ap.add_argument("--only", help="VARIANT:PATH pairs, comma-separated (default: all 20)")
    ap.add_argument("--repeat", type=int, default=1, help="runs of the slice per engine")
    add_run_options(ap, timeout=6000)
    add_no_card(ap)
    args = ap.parse_args()
    bitstream = json.loads((args.bitstream / "image.json").read_text())
    engines = (
        [int(x) for x in args.engines.split(",")]
        if args.engines
        else [e["index"] for e in bitstream["engines"]]
    )
    wanted = None if args.only is None else {tuple(x.split(":")) for x in args.only.split(",")}
    order = [(v, p) for v, p in ORDER if wanted is None or (v, p) in wanted]
    runner = JobRunner(
        args.timeout,
        resume=args.resume,
        scratch_root=args.scratch,
        programs=programs_directory(args),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    summary = earlier_summary(args) or dict(
        bitstream=bitstream["name"],
        pdi_sha256=bitstream["pdi"]["sha256"],
        engines=engines,
        card=not args.no_card,
        engine_mhz={str(k): bitstream["engines"][k]["mhz"] for k in engines},
        pairs={},
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )

    def command(variant, path, k, out):
        return RUN + [
            "ablation",
            str(args.bitstream),
            str(out),
            "--variant",
            variant,
            "--path",
            path,
            "--engine",
            str(k),
            "--repeat",
            str(args.repeat),
        ]

    if not args.no_card:
        summary["compile"] = compile_programs(
            args,
            [
                (key, command(v, p, k, compiled_out(args, key)))
                for v, p in order
                for k in engines
                for key in [(f"{v}-{p}", f"e{k}")]
                if not (args.resume and runner.done(args.out / key[0] / key[1]))
            ],
            first=[
                (f"{v}-{p}", f"e{k}")
                for v, p in order
                if v in ("stepwise", "caat")
                for k in engines
            ],
        )
    with guarded(
        runner,
        args.out / "sensors.jsonl",
        args.temperature_limit,
        args.power_limit,
        card=not args.no_card,
    ) as guard:
        for variant, path in order:
            if runner.stop.is_set() or time_is_up(args):
                break
            key = f"{variant}-{path}"
            records = {}

            def one(k, key=key, variant=variant, path=path):
                out = args.out / key / f"e{k}"
                job = command(variant, path, k, out) + (["--dry"] if args.no_card else [])
                records[k] = runner.run((key, f"e{k}"), job, out, args.out / key / f"e{k}.log")

            begun = time.time()
            in_threads(one, engines)
            pair = dict(wall_seconds=round(time.time() - begun, 1), engines={})
            for k in engines:
                entry = {
                    name: records[k].get(name)
                    for name in ("returncode", "wall_seconds", "resumed", "timeout")
                    if records[k].get(name) is not None
                }
                result = runner.done(args.out / key / f"e{k}")
                if result:
                    mhz = result.get("engine_mhz")
                    entry.update(
                        device_cycles=result["device_cycles"],
                        engine_mhz=mhz,
                        device_seconds=(
                            result["device_cycles"] / (mhz * 1e6)
                            if mhz and result["device_cycles"]
                            else result["device_seconds"]
                        ),
                        matches_reference=result["matches_reference"],
                        relative_error=result["relative_error"],
                    )
                pair["engines"][str(k)] = entry
            times = [e.get("device_seconds") for e in pair["engines"].values()]
            if times and all(times):
                pair["card_seconds_per_slice"] = 1.0 / sum(1.0 / t for t in times)
            checks = [e.get("matches_reference") for e in pair["engines"].values()]
            pair["matches_reference"] = None if None in checks else all(checks)
            summary["pairs"][key] = pair
            for name, other in summary["pairs"].items():
                base = summary["pairs"].get("tflux-" + name.split("-", 1)[1])
                if (
                    base
                    and base.get("card_seconds_per_slice")
                    and other.get("card_seconds_per_slice")
                ):
                    other["time_over_tflux"] = (
                        other["card_seconds_per_slice"] / base["card_seconds_per_slice"]
                    )
            summary["sensors"] = guard.record()
            (args.out / "summary.json").write_text(
                json.dumps(summary, indent=1, default=str) + "\n"
            )
            failed = [
                k
                for k in engines
                if records[k].get("returncode") != 0
                or pair["engines"][str(k)].get("matches_reference") is False
            ]
            state = "ok" if not failed else f"FAILED on engines {failed}"
            print(
                f"{time.strftime('%H:%M:%S')} {key}: {state}, {pair['wall_seconds']} s, "
                f"card {pair.get('card_seconds_per_slice')} s/slice, "
                f"reference match {pair['matches_reference']}",
                flush=True,
            )
    summary.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stop_reason=runner.reason)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    problems = [
        k
        for k, p in summary["pairs"].items()
        if any(e.get("returncode") != 0 for e in p["engines"].values())
        or p.get("matches_reference") is False
    ]
    print("problems:", problems or "none", runner.reason or "", flush=True)
    if (summary.get("sensors") or {}).get("tripped"):
        return STOPPED_BY_SENSORS
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
