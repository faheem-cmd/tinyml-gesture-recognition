"""Step 1: record labelled gesture samples from the board over USB serial.

Flash firmware/data_collection first. It streams "ax,ay,az" lines at 100 Hz.

Examples:
    python python/collect_data.py --list-ports
    python python/collect_data.py --port COM5 --label wave --subject P01 --count 30

Use pseudonymous subject ids (P01, P02, ...) rather than real names: the id
ends up in file names, and the recordings themselves are personal data.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import serial
from serial.tools import list_ports

from config import DATA_DIR, LABELS, NUM_AXES, SAMPLE_RATE_HZ


def parse_line(line: str):
    parts = line.strip().split(",")
    if len(parts) != NUM_AXES:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def record(ser: serial.Serial, num_samples: int, timeout_s: float):
    """Read `num_samples` valid rows from the serial stream."""
    ser.reset_input_buffer()
    ser.readline()  # drop a possibly partial first line
    rows = []
    deadline = time.monotonic() + timeout_s
    while len(rows) < num_samples and time.monotonic() < deadline:
        raw = ser.readline().decode("ascii", errors="ignore")
        values = parse_line(raw)
        if values is not None:
            rows.append(values)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="Serial port, e.g. COM5 or /dev/ttyACM0")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--label", choices=LABELS)
    p.add_argument("--subject", default="P01",
                   help="Pseudonymous id of the person performing the gesture")
    p.add_argument("--count", type=int, default=20, help="Recordings to capture")
    p.add_argument("--duration", type=float, default=2.0, help="Seconds per recording")
    p.add_argument("--countdown", type=int, default=2, help="Seconds before each recording")
    p.add_argument("--list-ports", action="store_true")
    args = p.parse_args()

    if args.list_ports:
        for port in list_ports.comports():
            print(f"{port.device}\t{port.description}")
        return
    if not args.port or not args.label:
        p.error("--port and --label are required (or use --list-ports)")
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.subject):
        p.error("--subject may only contain letters, digits and '-'")

    out_dir = DATA_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    num_samples = int(round(args.duration * SAMPLE_RATE_HZ))

    with serial.Serial(args.port, args.baud, timeout=1) as ser:
        time.sleep(2)  # opening the port can reset the board
        print(f"Recording '{args.label}' for subject {args.subject}: "
              f"{args.count} x {args.duration:.1f}s ({num_samples} samples each).")
        print("Vary speed, size, hand and posture between recordings.\n")

        saved = 0
        for i in range(args.count):
            try:
                input(f"[{i + 1}/{args.count}] Press Enter, then perform the gesture...")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            for s in range(args.countdown, 0, -1):
                print(f"  {s}...", flush=True)
                time.sleep(1)
            print("  GO", flush=True)

            rows = record(ser, num_samples, timeout_s=args.duration * 3 + 2)
            if len(rows) < num_samples:
                print(f"  only got {len(rows)}/{num_samples} samples; is the "
                      "data_collection sketch running? Skipped.")
                continue

            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = out_dir / f"{args.label}__{args.subject}__{stamp}_{i:03d}.csv"
            with open(path, "w", newline="") as f:
                f.write("ax,ay,az\n")
                for x, y, z in rows:
                    f.write(f"{x:.4f},{y:.4f},{z:.4f}\n")
            saved += 1
            print(f"  saved {path.relative_to(DATA_DIR.parent.parent)}")

    print(f"\nDone: {saved} recording(s) saved to {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except serial.SerialException as e:
        sys.exit(f"Serial error: {e}")
