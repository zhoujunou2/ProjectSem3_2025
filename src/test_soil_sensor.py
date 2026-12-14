#!/usr/bin/env python3
"""Digital soil-moisture sensor test for Raspberry Pi.

The FC-28-style module has two outputs:
  * DO: onboard comparator, digital HIGH/LOW (used by this script)
  * AO: analogue voltage, requires an external ADC (NOT measured here)

Wiring used for this test:
  VCC -> 3.3 V (3.3 V pin on the 40-pin header)
  GND -> GND    (ground pin on the 40-pin header)
  DO  -> GPIO17 (physical pin 11)
  AO  -> not connected

In the bench test, the probe read HIGH when dry around and LOW when it was
immersed in water; the comparator threshold is set by the blue potentiometer.

Usage:
  python3 src/test_soil_sensor.py                 # guided dry/wet/dry test
  python3 src/test_soil_sensor.py --watch 60      # log transitions for 60 s
  python3 src/test_soil_sensor.py --gpio 17 --output my_test.csv

Safety: keep the module PCB dry; immerse only the two metal probe prongs.
The GPIO input is 3.3 V logic only. Never feed 5 V into a Raspberry Pi GPIO.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_GPIO = 17


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the digital output (DO) of a soil-moisture module."
    )
    parser.add_argument(
        "--gpio",
        type=int,
        default=DEFAULT_GPIO,
        help=f"BCM GPIO number connected to DO (default: {DEFAULT_GPIO}).",
    )
    parser.add_argument(
        "--watch",
        type=float,
        metavar="SECONDS",
        help="Non-interactive mode: record for SECONDS and print every state change.",
    )
    parser.add_argument(
        "--phase-seconds",
        type=float,
        default=3.0,
        help="Sampling time per dry/wet/dry phase in guided mode (default: 3).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="Seconds between samples (default: 0.1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path (default: a timestamped file in the current directory).",
    )
    return parser.parse_args()


def describe(value: int) -> str:
    return "HIGH (1)" if value else "LOW (0)"


class Tester:
    def __init__(self, gpio_number: int, interval: float, output: Path):
        try:
            import RPi.GPIO as GPIO
        except ImportError as exc:
            raise SystemExit(
                "RPi.GPIO is not installed. On Raspberry Pi OS run: "
                "sudo apt install python3-rpi.gpio"
            ) from exc

        self.GPIO = GPIO
        self.gpio_number = gpio_number
        self.interval = interval
        self.output = output
        self.sample_index = 0
        self.phase = "idle"
        self.csv_file = None
        self.csv_writer = None

        output.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = output.open("w", newline="", encoding="utf-8")
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=["sample", "timestamp", "elapsed_s", "phase", "do_value"],
        )
        self.csv_writer.writeheader()
        self.csv_file.flush()

        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(gpio_number, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)

    def read_raw(self) -> int:
        return int(self.GPIO.input(self.gpio_number))

    def read_for(self, seconds: float, phase: str, report_changes: bool = False) -> list[int]:
        self.phase = phase
        samples: list[int] = []
        end = time.monotonic() + seconds
        last = None
        start = time.monotonic()

        while time.monotonic() < end:
            raw = self.read_raw()
            elapsed = time.monotonic() - start
            samples.append(raw)
            row = {
                "sample": str(self.sample_index),
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_s": f"{elapsed:.3f}",
                "phase": phase,
                "do_value": str(raw),
            }
            self.csv_writer.writerow(row)
            self.csv_file.flush()
            self.sample_index += 1

            if report_changes and (last is None or raw != last):
                print(f"  [{elapsed:6.2f} s] DO = {describe(raw)}")
            last = raw
            time.sleep(self.interval)
        return samples

    @staticmethod
    def dominant(samples: list[int]) -> tuple[int, int, int]:
        ones = sum(samples)
        zeros = len(samples) - ones
        return (1 if ones >= zeros else 0), ones, zeros

    def close(self) -> None:
        self.GPIO.cleanup(self.gpio_number)

    def write_csv(self) -> None:
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None


def default_output_path(mode: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.cwd() / f"soil_sensor_{mode}_{stamp}.csv"


def run_watch(tester: Tester, seconds: float, output: Path) -> None:
    print(f"Watching GPIO{tester.gpio_number} for {seconds:.0f} s. Every DO change is printed.")
    print(f"Initial DO: {describe(tester.read_raw())}")
    print("Move the probe between dry air/soil and water; keep the module dry.")
    samples = tester.read_for(seconds, phase="watch", report_changes=True)
    tester.close()
    tester.write_csv()
    ones = sum(samples)
    print()
    print(f"Recorded {len(samples)} samples, {ones} HIGH and {len(samples) - ones} LOW.")
    print(f"CSV written to: {output}")
    print("A change in DO while the probe is moved in/out of water proves the digital output works.")


def run_guided(tester: Tester, seconds: float, output: Path) -> bool:
    print("Guided test: dry -> wet -> dry. Keep the module PCB dry; only immerse the probe.")
    print(f"GPIO{tester.gpio_number} initial DO: {describe(tester.read_raw())}")
    print()

    input("Step 1/3 - Keep the probe in dry air/soil. Press Enter when ready: ")
    dry_1 = tester.read_for(seconds, phase="dry_1")
    input("Step 2/3 - Immerse the metal probe in water (not the module). Press Enter when ready: ")
    wet = tester.read_for(seconds, phase="wet")
    input("Step 3/3 - Remove the probe from the water and let it drain. Press Enter when ready: ")
    dry_2 = tester.read_for(seconds, phase="dry_2")

    tester.close()
    tester.write_csv()

    dry_1_value, dry_1_high, dry_1_low = tester.dominant(dry_1)
    wet_value, wet_high, wet_low = tester.dominant(wet)
    dry_2_value, dry_2_high, dry_2_low = tester.dominant(dry_2)

    print()
    print("Phase summaries (majority vote):")
    print(f"  dry 1: {describe(dry_1_value)}  (HIGH={dry_1_high}, LOW={dry_1_low})")
    print(f"  wet  : {describe(wet_value)}  (HIGH={wet_high}, LOW={wet_low})")
    print(f"  dry 2: {describe(dry_2_value)}  (HIGH={dry_2_high}, LOW={dry_2_low})")
    print(f"CSV written to: {output}")
    print()

    changed = dry_1_value != wet_value
    returned = dry_2_value == dry_1_value

    if changed:
        print(
            f"PASS: DO changed from {describe(dry_1_value)} in dry conditions to "
            f"{describe(wet_value)} in water."
        )
    else:
        print(
            "FAIL: DO did not change between dry and wet conditions. "
            "Check the probe insertion and slowly adjust the blue threshold potentiometer."
        )
        print(
            "      The sensor must use 3.3 V (not 5 V) on the Raspberry Pi header."
        )
    print(f"Returned to the dry level after removal: {'YES' if returned else 'NO'}.")
    print()
    print(
        "NOTE: This verifies the digital wet/dry output only. A continuous moisture "
        "percentage needs the AO pin connected to an ADC (e.g. ADS1115)."
    )
    return changed


def main() -> int:
    args = parse_args()
    if args.phase_seconds <= 0 or args.interval <= 0:
        print("--phase-seconds and --interval must be positive.", file=sys.stderr)
        return 2

    mode = "watch" if args.watch is not None else "guided"
    output = args.output or default_output_path(mode)
    tester = Tester(args.gpio, args.interval, output)
    try:
        if args.watch is not None:
            run_watch(tester, args.watch, output)
            return 0
        changed = run_guided(tester, args.phase_seconds, output)
        return 0 if changed else 1
    except KeyboardInterrupt:
        tester.close()
        tester.write_csv()
        print(f"\nInterrupted. Partial CSV written to: {output}")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
