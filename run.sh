#!/usr/bin/env bash
# The experiments of the paper, one command each.
#
#   ./run.sh COMMAND [OPTION ...]
#
# Without a card:
#   check               compile one path for both engine kinds, without measuring (2 min)
#   paper               the paper's tables, numbers and figures from our measurements in
#                       reference/measurements/: results/paper/ (1 min)
#   report              compare results/ with reference/tables/: results/tables/, with comparison.csv
#   figures             the paper's figures from reference/tables/ and results/tables/, side by
#                       side: results/figures/
#
# With a V80 that runs the TFlux bitstream and its drivers (README.md, step 2):
#   check-card          test the card and every engine, then measure one path (1 min)
#   main                E1: the time of the 21 paths (5 min)
#   slice-size          E2: m20 at slice ranks 25 to 31 and zcz at 30 to 32 (0.5 h)
#   ablation            E3: the ablation on all six engines, with the regions of every engine (20 min)
#   beyond-rcs          E4: the stems of a kicked Ising and two QAOA circuits (5 min)
#   power EXPERIMENT    the power and energy of E1 (main, 0.5 h) or E2 (slice-size, 0.7 h). It is
#                       the only command that runs all six engines at full load; run it last.
#
# With an NVIDIA GPU, in the environment of gpu/README.md:
#   gpu MODEL INDEX     E1: cuTENSOR and cuTensorNet on the 21 paths (0.5 h). MODEL is rtx3090,
#                       a100 or rtx_pro_6000, INDEX the GPU's number in nvidia-smi
#   gpu-slice-size MODEL INDEX
#                       E2: the largest slices that fit in the GPU's memory, and m20 at every
#                       slice rank up to them (0.7 h)
#
# Every experiment writes to results/ and ends with the report. When it is started again, it keeps
# the finished jobs and runs the others. OPTIONs go to the scripts behind the command, for example
#   ./run.sh main --stop-at 17:30      start nothing after the next 17:30, for a time-limited booking;
#                                      it holds for all scripts of the command
#   ./run.sh main --only m10-path1     one path
# RESULTS=DIR in the environment replaces results/.
set -euo pipefail
cd "$(dirname "$0")"
RESULTS=${RESULTS:-results}
failed=0

usage() { sed -n '2,/^set -/{/^set -/!s/^# \{0,1\}//p}' "$0"; }

# A Python that imports the module $1. With $2 = tflux it must also be CPython 3.10, for which tflux/ is compiled.
find_python() {
    local test="import $1"
    if [ "${2:-}" = tflux ]; then test="$test; import sys; sys.exit(sys.version_info[:2] != (3, 10))"; fi
    for python in .venv/bin/python python3.10 python3; do
        if "$python" -c "$test" 2> /dev/null; then return; fi
    done
    echo "This needs CPython 3.10 with the packages of requirements.txt. For example:" >&2
    echo "    python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
}

# Run a measurement script. If the sensors stopped it (exit status 3), nothing else starts. After
# another problem the rest still runs; the report names the problem, and run.sh fails at the end.
measure() {
    echo "+ $*"
    local status=0
    "$@" || status=$?
    if [ "$status" = 3 ]; then exit 3; fi
    if [ "$status" != 0 ]; then failed=1; fi
}

report() {
    python3 analysis/report.py "$RESULTS" || failed=$?
    exit "$failed"
}

command=${1:-help}
shift || true
# --stop-at HH:MM becomes the date and time of the next HH:MM here, once: the second script of a
# command, which starts after the first, must not take the HH:MM of the next day.
options=()
while [ $# -gt 0 ]; do
    case $1 in
        --stop-at | --stop-at=*)
            if [ "$1" = --stop-at ]; then end=${2:-}; shift; else end=${1#*=}; fi
            end=$(python3 board/jobs.py "$end")
            options+=(--stop-at "$end")
            echo "Nothing starts after $end."
            ;;
        *) options+=("$1") ;;
    esac
    shift
done
set -- ${options[@]+"${options[@]}"}
case $command in
    check | check-card | main | slice-size | ablation | beyond-rcs | power) find_python numpy tflux ;;
    figures | paper) find_python matplotlib ;;
esac
# The measurements need the card with the TFlux bitstream and the drivers (README.md, step 2).
case $command in
    main | slice-size | ablation | beyond-rcs | power)
        if ! compgen -G '/dev/slash_ctl*' > /dev/null; then
            echo "No card with the TFlux drivers (/dev/slash_ctl*). Set up the card first, as in" \
                "README.md, step 2, and run ./run.sh check-card." >&2
            exit 1
        fi
        ;;
esac
case $command in
    check)
        digest=$("$python" -c \
            "import json; print(json.load(open('bitstream/image.json'))['pdi']['sha256'])")
        echo "$digest  bitstream/tflux_v80.pdi" | sha256sum --check
        rm -rf -- "$RESULTS/no-card"
        measure "$python" board/measure_time.py bitstream workloads/main "$RESULTS/no-card" \
            --only m10-path1 --no-card "$@"
        if [ "$failed" = 0 ]; then
            echo "check passed: the software works on this host. Nothing was measured."
        fi
        exit "$failed"
        ;;
    check-card)
        measure "$python" board/run.py check bitstream --log "$RESULTS/check-card" \
            --steps env,sensors,regs,dma,golden,tail,parallel \
            --ami-tool drivers/ami/app/build/ami_tool \
            --bundle workloads/golden/m10-engine512 --bundle workloads/golden/m10-engine256 \
            --tail-bundle workloads/golden/m10-tail
        if [ "$failed" != 0 ]; then exit 1; fi
        measure "$python" board/measure_time.py bitstream workloads/main "$RESULTS/main/time" \
            --only m10-path1 --resume "$@"
        report
        ;;
    main | slice-size)
        # The time of every path. The power is measured by ./run.sh power.
        workloads=workloads/main
        if [ "$command" = slice-size ]; then workloads=workloads/slice_size; fi
        measure "$python" board/measure_time.py bitstream "$workloads" "$RESULTS/$command/time" \
            --resume "$@"
        report
        ;;
    power)
        # Every path is recorded, then replayed on all engines (for slice-size, the slices of
        # Table 5 only).
        case ${1:-} in
            main) workloads=workloads/main ;;
            slice-size) workloads=workloads/slice_size ;;
            *) usage >&2; exit 2 ;;
        esac
        experiment=$1
        shift
        measure "$python" board/measure_power.py bitstream "$workloads" "$RESULTS/$experiment/power" \
            --resume "$@"
        report
        ;;
    ablation)
        measure "$python" board/measure_ablation.py bitstream "$RESULTS/ablation" --resume "$@"
        report
        ;;
    beyond-rcs)
        measure "$python" board/measure_time.py bitstream workloads/beyond_rcs \
            "$RESULTS/beyond-rcs/time" --resume "$@"
        report
        ;;
    gpu | gpu-slice-size)
        if [ $# -lt 2 ]; then usage >&2; exit 2; fi
        model=$1 index=$2
        shift 2
        if [ "$command" = gpu ]; then sets=main; else sets=largest,m20_ranks; fi
        : "${CONDA_PREFIX:?activate the environment of gpu/README.md first}"
        make -C gpu/cutensor CUDA_HOME="$CONDA_PREFIX" CUTENSOR_ROOT="$CONDA_PREFIX"
        measure python gpu/run_all.py "$RESULTS/gpu-$model" --model "$model" --gpu "$index" \
            --set "$sets" --resume "$@"
        report
        ;;
    report) report ;;
    paper)
        # Our measurements in place of yours: the report computes every table again and compares it
        # with reference/tables/, and the figures show both sides, which must be the same.
        rm -rf -- "$RESULTS/paper"
        mkdir -p "$RESULTS"
        cp -r reference/measurements "$RESULTS/paper"
        status=0
        python3 analysis/report.py "$RESULTS/paper" || status=$?
        "$python" analysis/figures.py "$RESULTS/paper" --title "Computed from our measurements"
        exit "$status"
        ;;
    figures)
        status=0
        python3 analysis/report.py "$RESULTS" > /dev/null || status=$?
        if [ "$status" = 1 ]; then
            echo "The report found wrong results; ./run.sh report names them. The figures leave out" \
                "wrong slice values and show the other numbers." >&2
        fi
        "$python" analysis/figures.py "$RESULTS"
        ;;
    help | -h | --help) usage ;;
    *)
        echo "unknown command $command" >&2
        usage >&2
        exit 2
        ;;
esac
