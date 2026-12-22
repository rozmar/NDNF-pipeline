#!/usr/bin/env python3
"""Measure how server fan speed depends on the NVIDIA GPU power limit,
while your own job (prediction, training) is running.

    0. sudo python3 fan_calibration.py --mic-test    check the microphone (optional)
    1. sudo python3 fan_calibration.py      start this first, it records the idle fans
    2. start the prediction when it says so; the script notices it by itself

For each power limit it waits for the fans to settle, then averages fan RPM,
temperatures and GPU clock. The original GPU settings are put back and checked at the
end, also after Ctrl-C, an error, or when the prediction finishes early.

Results: summary.csv (one line per limit), samples.csv (every sample, with all server
sensors), sounds/ (one short recording per limit), diagnostics/ (full reports before, after each step, and after the run).

    sudo python3 fan_calibration.py --both-ways             # up and down again
    sudo python3 fan_calibration.py --limits 100 125 150    # fewer steps
    python3 fan_calibration.py --plot RESULT_FOLDER         # draw the figure (no sudo)

Sound: a microphone found by "arecord -l" is used by itself (--mic none turns it off).
Its level is A-weighted, like dB(A), but not calibrated: only differences count.

Needs nvidia-smi and ipmitool; arecord for sound; only the plot needs matplotlib.
Run it inside tmux so it survives a lost SSH connection.
"""
import argparse
import cmath
import csv
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import wave
from array import array
from datetime import datetime
from pathlib import Path
from statistics import mean, median

GPU_FIELDS = ["temperature.gpu", "power.draw", "power.limit",
              "utilization.gpu", "clocks.sm", "clocks_event_reasons.active"]
GPU_EXTRA = ["pstate", "utilization.memory", "memory.used", "clocks.mem",
             "utilization.decoder", "pcie.link.gen.current", "pcie.link.width.current",
             "ecc.errors.uncorrected.volatile.total", "clocks_event_reasons.active"]
HOST_COLS = ["cpu_mhz_mean", "load_1min", "ram_used_gb"]
POWER_CAP = 0x4                      # the power limit is holding the GPU back
OVERHEATING = 0x8 | 0x20 | 0x40      # HW slowdown, SW thermal, HW thermal
BUSY_PCT = 10                        # GPU utilisation that counts as "the job is running"
AVERAGED = ["fan_mean_rpm", "fan_max_rpm", "sound_dbfs_a", "gpu_temp_c", "gpu_power_w", "gpu_util_pct",
            "gpu_clock_mhz", "at_limit_pct", "cpu_max_c", "cpu_used_pct", "inlet_c", "exhaust_c"]
SAMPLE_COLS = ["time", "step", "pass", "phase", "limit_w", *AVERAGED, "sound_peak_dbfs",
               "overheating"]


class Stop(Exception):
    """End the run early, but clean up and keep the data."""


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {(p.stderr or p.stdout).strip()}")
    return p.stdout


# ---------- reading the hardware ----------

def gpu_query(gpu, fields):
    out = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(fields),
               "--format=csv,noheader,nounits"])
    return [v.strip() for v in out.strip().splitlines()[0].split(",")]


def read_gpu(gpu):
    temp, power, limit, util, clock, reasons = gpu_query(gpu, GPU_FIELDS)
    reasons = int(reasons, 16)
    return {"gpu_temp_c": float(temp), "gpu_power_w": float(power), "limit_w": float(limit),
            "gpu_util_pct": float(util), "gpu_clock_mhz": float(clock),
            "at_limit_pct": 100 if reasons & POWER_CAP else 0,
            "overheating": int(bool(reasons & OVERHEATING))}


def read_sensors():
    """All analog server sensors as [(name, value or None, unit)], from lines like
    'Fan1 RPM | 30h | ok | 7.1 | 11040 RPM'. Repeated names get their entity number."""
    lines = [[c.strip() for c in line.split("|")]
             for line in run(["ipmitool", "sdr", "elist", "full"]).splitlines()]
    lines = [c for c in lines if len(c) == 5]
    names = [c[0] for c in lines]
    found = []
    for name, _, _, entity, reading in lines:
        m = re.match(r"(-?\d+(?:\.\d+)?)\s+(\S.*)$", reading)
        found.append((name if names.count(name) == 1 else f"{name} ({entity})",
                      float(m.group(1)) if m else None, m.group(2) if m else ""))
    return found


def read_server():
    """Every sensor, plus a few summary columns. A failed read leaves blanks, not a crash."""
    row, fans, cpus = {}, [], []
    try:
        for name, value, unit in read_sensors():
            row[name] = "" if value is None else value
            low = name.lower()
            if value is None:
                continue
            if unit == "RPM":
                fans.append(value)
            elif unit == "degrees C":
                if "inlet" in low:
                    row["inlet_c"] = value
                elif "exhaust" in low:
                    row["exhaust_c"] = value
                elif low.startswith(("temp", "cpu")):  # Dell calls the CPUs "Temp"
                    cpus.append(value)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        print(f"  warning: {e}")
    if fans:
        row["fan_mean_rpm"], row["fan_max_rpm"] = round(mean(fans)), max(fans)
    if cpus:
        row["cpu_max_c"] = max(cpus)
    return row


def cpu_times():
    t = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return sum(t), t[3] + t[4]  # total, idle + waiting for disk


def read_host(before):
    """CPU use since the previous sample, CPU clock, load and memory of the server."""
    total, idle = cpu_times()
    row = {"load_1min": os.getloadavg()[0]}
    if total > before[0]:
        row["cpu_used_pct"] = round(100 * (1 - (idle - before[1]) / (total - before[0])), 1)
    mhz = re.findall(r"cpu MHz\s*:\s*([\d.]+)", Path("/proc/cpuinfo").read_text())
    if mhz:
        row["cpu_mhz_mean"] = round(mean(map(float, mhz)))
    mem = dict(re.findall(r"^(\w+):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M))
    row["ram_used_gb"] = round((int(mem["MemTotal"]) - int(mem["MemAvailable"])) / 1048576, 1)
    return row, (total, idle)


def snapshot(folder, label):
    """Save the complete text reports. Never stops the run."""
    (folder / "diagnostics").mkdir(exist_ok=True)
    for name, cmd in (("gpu", ["nvidia-smi", "-q"]),
                      ("sensors", ["ipmitool", "sdr", "elist", "all"]),
                      ("event_log", ["ipmitool", "sel", "elist"])):
        try:
            text = run(cmd)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            text = f"not available: {e}\n"
        (folder / "diagnostics" / f"{label}_{name}.txt").write_text(text)


# ---------- microphone ----------

RATE = 48000


def a_weighting():
    """First-order filters that together make the A-weighting curve, and their gain."""
    filters = []
    for freq, kind in ((20.6, "high"), (20.6, "high"), (107.7, "high"), (737.9, "high"),
                       (12194, "low"), (12194, "low")):
        k = math.tan(math.pi * freq / RATE)
        b0 = (1 if kind == "high" else k) / (1 + k)
        filters.append((b0, -b0 if kind == "high" else b0, (1 - k) / (1 + k)))
    z = cmath.exp(-2j * math.pi * 1000 / RATE)  # 0 dB at 1 kHz by definition
    gain = 1.0
    for b0, b1, a in filters:
        gain /= abs((b0 + b1 * z) / (1 - a * z))
    return filters, gain


def sound_level(samples):
    """(A-weighted level, peak), both in dB relative to the loudest recordable sound.
    The level is the median of 1/4 s blocks, so a voice or a door hardly changes it."""
    data = [x / 32768 for x in samples]
    peak = max(map(abs, data), default=0)
    filters, gain = a_weighting()
    for b0, b1, a in filters:
        x1 = y = 0.0
        for i, x in enumerate(data):
            y = b0 * x + b1 * x1 + a * y
            x1 = x
            data[i] = y
    data = data[RATE // 2:]  # skip the switch-on click
    size = RATE // 4
    blocks = [sum(x * x for x in data[i:i + size]) / size
              for i in range(0, len(data) - size + 1, size)]
    if not blocks:
        raise RuntimeError("the recording is too short")
    db = [10 * math.log10(max(b * gain * gain * 2, 1e-12)) for b in blocks]
    return round(median(db), 1), round(20 * math.log10(max(peak, 1e-6)), 1)


class Microphone:
    def __init__(self, device, seconds):
        self.device, self.seconds, self.agc = device, seconds, None
        self.card = re.sub(r"^.*?:(CARD=)?", "", device).split(",")[0]
        # Automatic gain would hide the differences we want to measure.
        try:
            controls = run(["amixer", "-c", self.card, "scontrols"])
            m = re.search(r"'([^']*Auto Gain[^']*)'", controls)
            if m and "[on]" in run(["amixer", "-c", self.card, "sget", m.group(1)]):
                run(["amixer", "-c", self.card, "sset", m.group(1), "off"])
                self.agc = m.group(1)
                print("Microphone: automatic gain switched off for the measurement.")
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            print(f"Microphone: could not check automatic gain ({e}).")

    @staticmethod
    def find():
        """First recording device in 'arecord -l', or None."""
        try:
            m = re.search(r"^card \d+: (\S+) \[.*?\], device (\d+):",
                          run(["arecord", "-l"]), re.M)
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            return None
        return f"plughw:CARD={m.group(1)},DEV={m.group(2)}" if m else None

    def start(self):
        out = tempfile.TemporaryFile()
        err = tempfile.TemporaryFile()
        proc = subprocess.Popen(["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-c", "1",
                                 "-r", str(RATE), "-t", "raw", "-d", str(self.seconds)],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        return proc, out, err

    def finish(self, recording):
        """Wait for the clip. Returns (columns, samples)."""
        proc, out, err = recording
        with out, err:
            try:
                code = proc.wait(self.seconds + 10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("the microphone does not answer") from None
            out.seek(0)
            err.seek(0)
            raw = out.read()
            if code != 0:
                raise RuntimeError(err.read().decode(errors="replace").strip() or "arecord failed")
        samples = array("h", raw[:len(raw) // 2 * 2])
        level, peak = sound_level(samples)
        return {"sound_dbfs_a": level, "sound_peak_dbfs": peak}, samples

    def restore(self):
        if self.agc:
            try:
                run(["amixer", "-c", self.card, "sset", self.agc, "on"])
                print("Microphone: automatic gain switched back on.")
            except Exception as e:
                print(f"Microphone: could not switch automatic gain back on ({e}).")


def save_wav(path, samples):
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())


def check_microphone(mic, wav=None):
    """Record once and say whether the result is usable."""
    row, samples = mic.finish(mic.start())
    level, peak = row["sound_dbfs_a"], row["sound_peak_dbfs"]
    print(f"Microphone {mic.device}: level {level} dB, loudest peak {peak} dB (0 = maximum)")
    if peak < -80:
        print("  PROBLEM: silence. Is the headset's mute button on, or its volume at zero?")
    elif peak > -25:
        print("  PROBLEM: little room for louder sound, it may distort when the fans speed up.\n"
              "  Move it further away, or lower the recording volume (F4 in: alsamixer -c "
              f"{mic.card})")
    else:
        print("  OK")
    if wav:
        save_wav(wav, samples)
        print(f"  Saved {wav}, listen to it to be sure.")


# ---------- changing and restoring settings ----------

def set_limit(gpu, watts):
    run(["nvidia-smi", "-i", str(gpu), "-pl", f"{watts:g}"])


def set_persistence(gpu, mode):
    run(["nvidia-smi", "-i", str(gpu), "-pm", "1" if mode == "Enabled" else "0"])


def restore(gpu, watts, persistence):
    """Put both settings back and read them again to be sure. Tries three times."""
    error = ""
    for attempt in range(3):
        try:
            set_limit(gpu, watts)
            now = float(gpu_query(gpu, ["power.limit"])[0])
            if abs(now - watts) > 0.5:
                raise RuntimeError(f"the limit reads {now:g} W")
            set_persistence(gpu, persistence)
            mode = gpu_query(gpu, ["persistence_mode"])[0]
            if mode != persistence:
                raise RuntimeError(f"persistence mode reads {mode}")
            print(f"\nOriginal settings restored and checked: power limit {now:g} W, "
                  f"persistence mode {mode}.")
            return True
        except Exception as e:
            error = e
            time.sleep(2)
    print(f"\n!!! COULD NOT RESTORE THE SETTINGS ({error}). Run this by hand:\n"
          f"    sudo nvidia-smi -i {gpu} -pl {watts:g}")
    return False


# ---------- experiment ----------

class Recorder:
    def __init__(self, folder, sensors, args, mic):
        self.args, self.rows, self.last_busy, self.cpu = args, [], None, cpu_times()
        self.folder, self.mic, self.clips = folder, mic, []
        self.file = open(folder / "samples.csv", "w", newline="")
        self.csv = csv.DictWriter(self.file, SAMPLE_COLS + HOST_COLS
                                  + [f"gpu {x}" for x in GPU_EXTRA] + sensors, extrasaction="ignore")
        self.csv.writeheader()

    def sample(self, step, direction, phase, note):
        recording = self.mic.start() if self.mic else None  # runs while the sensors are read
        gpu = read_gpu(self.args.gpu)
        extra = zip([f"gpu {x}" for x in GPU_EXTRA],
                    gpu_query(self.args.gpu, GPU_EXTRA) if GPU_EXTRA else [])
        server = read_server()
        host, self.cpu = read_host(self.cpu)
        sound = {}
        if recording:
            try:
                sound, samples = self.mic.finish(recording)
                if phase in ("idle", "measure"):
                    self.clips = [*self.clips, (sound["sound_dbfs_a"], samples)][-30:]
            except RuntimeError as e:
                print(f"  warning: no sound for this sample: {e}")
        row = {"time": datetime.now().isoformat(timespec="seconds"), "step": step,
               "pass": direction, "phase": phase, **gpu, **dict(extra), **host, **server, **sound}
        self.rows.append(row)
        self.csv.writerow(row)
        self.file.flush()
        print(f"  {phase:<7} {note} | limit {gpu['limit_w']:.0f} W, draw {gpu['gpu_power_w']:.0f} W"
              f" | GPU {gpu['gpu_temp_c']:.0f} C, {gpu['gpu_util_pct']:.0f}% busy"
              f" | fans {server.get('fan_mean_rpm', '?')} RPM"
              + (f" | sound {sound['sound_dbfs_a']} dB" if sound else ""), flush=True)
        if gpu["gpu_temp_c"] >= self.args.max_temp:
            raise Stop(f"GPU reached {gpu['gpu_temp_c']:.0f} C "
                       f"(--max-temp is {self.args.max_temp:g} C)")
        return row

    def save_clip(self, name):
        """Keep the most typical recording of this step (the one with the median level)."""
        clips, self.clips = sorted(self.clips, key=lambda c: c[0]), []
        if clips:
            save_wav(self.folder / "sounds" / f"{name}.wav", clips[len(clips) // 2][1])

    def wait_for_job(self):
        """Record the idle server until the job starts."""
        start, told = time.monotonic(), False
        while True:
            t0 = time.monotonic()
            row = self.sample(0, "idle", "idle", f"{(t0 - start) / 60:4.1f} min")
            if row["gpu_util_pct"] >= BUSY_PCT:
                row["phase"] = "started"  # not idle any more, leave it out of the average
                self.clips = self.clips[:-1]
                return
            if not told and t0 - start >= self.args.measure * 60:
                print("\n>>> Idle recorded. START THE PREDICTION NOW (I'll wait for it).\n")
                told = True
            time.sleep(max(0, self.args.interval - (time.monotonic() - t0)))

    def hold(self, step, direction, phase, minutes, target):
        """Sample for `minutes`; stop if the job has ended."""
        end = time.monotonic() + minutes * 60
        while True:
            t0 = time.monotonic()
            row = self.sample(step, direction, phase, f"{max(0, end - t0) / 60:4.1f} min left")
            if row["gpu_util_pct"] >= BUSY_PCT or self.last_busy is None:
                self.last_busy = t0
            elif t0 - self.last_busy >= self.args.max_gap * 60:
                raise Stop(f"the GPU has been idle for {self.args.max_gap:g} min, "
                           "so the job seems to have finished")
            if abs(row["limit_w"] - target) > 0.5:
                raise Stop(f"the power limit is {row['limit_w']:g} W instead of {target:g} W; "
                           "something else changed it")
            if time.monotonic() >= end:
                return
            time.sleep(max(0, min(self.args.interval - (time.monotonic() - t0),
                                  end - time.monotonic())))


def average(rows, key):
    values = [r[key] for r in rows if r.get(key) not in (None, "")]
    return round(mean(values), 1) if values else ""


def summarise(rows, args):
    """One line per step, using only the samples taken after settling."""
    n = len(rows)
    while n and rows[n - 1]["step"] > 0 and rows[n - 1]["gpu_util_pct"] < BUSY_PCT:
        n -= 1  # the job had already finished: leave these out of the averages
    if n < len(rows):
        print(f"\nThe last {len(rows) - n} samples had an idle GPU and are not averaged.")
    rows, out = rows[:n], []
    for step in sorted({r["step"] for r in rows}):
        part = [r for r in rows if r["step"] == step and r["phase"] in ("measure", "idle")]
        if step == 0:  # idle: the last minutes before the job started
            part = part[-max(1, round(args.measure * 60 / args.interval)):]
        if not part:
            continue
        line = {"step": step, "pass": part[0]["pass"], "limit_w": part[0]["limit_w"],
                "samples": len(part), **{k: average(part, k) for k in AVERAGED},
                "overheating": int(any(r["overheating"] for r in part)), "settled": "",
                "sound_distorted": int(any(r.get("sound_peak_dbfs", -99) > -0.5 for r in part))}
        # Settled = the first and second half of the measuring window agree.
        half = len(part) // 2
        if half:
            f1, f2 = (average(p, "fan_mean_rpm") for p in (part[:half], part[half:]))
            t1, t2 = (average(p, "gpu_temp_c") for p in (part[:half], part[half:]))
            if f1 and f2:
                line["settled"] = "yes" if abs(f2 - f1) <= 0.03 * f1 and abs(t2 - t1) <= 2 else "no"
        out.append(line)
    # Sound relative to the idle server, or else to the quietest step.
    levels = [s["sound_dbfs_a"] for s in out if s["sound_dbfs_a"] != ""]
    for s in out:
        s["sound_rel_db"] = ""
        if levels and s["sound_dbfs_a"] != "":
            base = out[0]["sound_dbfs_a"] if out[0]["pass"] == "idle" else ""
            s["sound_rel_db"] = round(s["sound_dbfs_a"] - (min(levels) if base == "" else base), 1)
    return out


def print_table(summary):
    cols = [("fan RPM", "fan_mean_rpm"), ("sound dB*", "sound_rel_db"),
            ("GPU C", "gpu_temp_c"), ("draw W", "gpu_power_w"),
            ("busy %", "gpu_util_pct"), ("at limit %", "at_limit_pct"),
            ("clock MHz", "gpu_clock_mhz"), ("CPU C", "cpu_max_c"), ("CPU %", "cpu_used_pct"), ("settled", "settled")]
    print("\npass   limit W" + "".join(f"{title:>11}" for title, _ in cols))
    for s in summary:
        limit = "-" if s["pass"] == "idle" else f"{s['limit_w']:.0f}"
        print(f"{s['pass']:<6}{limit:>8}" + "".join(f"{s[key]:>11}" for _, key in cols))
    if any(s["sound_rel_db"] != "" for s in summary):
        print("* louder than " + ("the idle server" if summary[0]["pass"] == "idle"
                                  else "the quietest step") + ", A-weighted")
    steps = [s for s in summary if s["pass"] != "idle"]
    if any(s["settled"] == "no" for s in steps):
        print("\n'settled: no' = fans or GPU were still changing. Use a longer --settle, "
              "or the job itself is uneven.")
    if any(s["at_limit_pct"] < 10 for s in steps):
        print("\n'at limit %' near 0 = the job needs less power than that limit, "
              "so the limit has no effect there.")
    if steps and max(s["gpu_util_pct"] for s in steps) - min(s["gpu_util_pct"] for s in steps) > 15:
        print("\nThe GPU was not equally busy in all steps, so compare them with care.")
    if any(s["sound_distorted"] for s in steps):
        print("\nThe sound was too loud for the microphone in at least one step (sound_distorted "
              "in summary.csv), so that level is too low. Lower the recording volume and repeat.")
    if any(s["overheating"] for s in steps):
        print("\nWARNING: the GPU slowed itself down because of heat in at least one step.")


def plot(folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nNo matplotlib in this Python, so no figure yet. To draw it, without sudo:\n"
              f"  ~/miniforge3/envs/litpose/bin/python {Path(__file__).resolve()} --plot {folder}")
        return
    with open(folder / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    idle = next((r for r in rows if r["pass"] == "idle"), None)
    panels = [("fan_mean_rpm", "Fan speed (RPM, mean of all fans)"),
              ("gpu_temp_c", "GPU temperature (°C)"),
              ("gpu_power_w", "Power the GPU really used (W)"),
              ("gpu_clock_mhz", "GPU clock (MHz), a rough guide to speed")]
    blue, ink, muted = "#257de0", "#191919", "#666666"
    sound = any(r.get("sound_rel_db") and r["pass"] != "idle" for r in rows)
    if sound:
        than = "idle" if idle and idle["sound_rel_db"] else "the quietest step"
        panels.insert(1, ("sound_rel_db", f"Sound (dB louder than {than}, A-weighted)"))
    fig, axes = plt.subplots(2, 3 if sound else 2, figsize=(14 if sound else 10, 7),
                             facecolor="white")
    for ax, (key, title) in zip(axes.flat, panels):
        for direction, style, face in (("up", "-", blue), ("down", "--", "white")):
            pts = sorted((float(r["limit_w"]), float(r[key])) for r in rows
                         if r["pass"] == direction and r[key])
            if pts:
                ax.plot(*zip(*pts), style, marker="o", ms=8, lw=2, color=blue,
                        markerfacecolor=face, markeredgewidth=1.5,
                        label=f"limit going {direction}")
        if idle and idle[key] and key != "gpu_clock_mhz":
            y = float(idle[key])
            ax.axhline(y, color=muted, lw=1, ls=":")
            ax.annotate("GPU idle", (0.99, y), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", ha="right",
                        color=muted, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("GPU power limit (W)", color=muted)
    if sound:
        ax = axes.flat[5]
        for r in rows:
            if r["sound_rel_db"] and r["fan_mean_rpm"]:
                x, y = float(r["fan_mean_rpm"]), float(r["sound_rel_db"])
                ax.plot(x, y, "o", ms=8, color=blue, markeredgewidth=1.5,
                        markerfacecolor="white" if r["pass"] == "down" else blue)
                if r["pass"] != "down":
                    ax.annotate("idle" if r["pass"] == "idle" else f"{float(r['limit_w']):g} W",
                                (x, y), xytext=(8, -4), textcoords="offset points",
                                color=muted, fontsize=9, va="top")
        ax.set_title("Sound against fan speed (same dB)", loc="left", fontsize=10.5, color=ink)
        ax.set_xlabel("Fan speed (RPM)", color=muted)
    for ax in axes.flat:
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        ax.margins(x=0.09, y=0.12)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#c4c4c4")
    if any(r["pass"] == "down" for r in rows):
        axes.flat[0].legend(frameon=False, fontsize=9, labelcolor=ink)
    fig.tight_layout(w_pad=2.5, h_pad=2)
    fig.savefig(folder / "fan_calibration.png", dpi=160)
    print(f"\nFigure: {folder / 'fan_calibration.png'}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limits", type=float, nargs="+", metavar="W",
                   help="power limits to test (default: the card's range in 10 W steps)")
    p.add_argument("--settle", type=float, default=6, help="minutes to wait per step (6)")
    p.add_argument("--measure", type=float, default=3, help="minutes to average per step (3)")
    p.add_argument("--warmup", type=float, default=5, help="extra minutes before step 1 (5)")
    p.add_argument("--interval", type=float, default=10, help="seconds between samples (10)")
    p.add_argument("--max-gap", type=float, default=3,
                   help="stop when the GPU has been idle for this many minutes (3)")
    p.add_argument("--max-temp", type=float, default=88, help="stop at this GPU temperature (88)")
    p.add_argument("--both-ways", action="store_true", help="also go back down, to check for drift")
    p.add_argument("--mic", default="auto", help="ALSA device, 'none', or 'auto' (default)")
    p.add_argument("--clip", type=int, default=5, help="seconds of sound per sample (5)")
    p.add_argument("--mic-test", action="store_true", help="record once, save it, and quit")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", type=Path, help="result folder")
    p.add_argument("--plot", type=Path, metavar="FOLDER", help="only draw the figure")
    return p.parse_args()


def main():
    args = parse_args()
    if args.plot:
        plot(args.plot)
        return

    # --- checks, before anything is changed ---
    if os.geteuid() != 0:
        sys.exit("Run it with sudo: changing the limit and reading the fans need root.")
    device = Microphone.find() if args.mic == "auto" else args.mic
    if args.mic_test:
        if not device or device == "none":
            sys.exit("No microphone found. Check: sudo arecord -l")
        mic = Microphone(device, args.clip)
        try:
            check_microphone(mic, Path("mic_test.wav").resolve())
        except RuntimeError as e:
            sys.exit(f"Microphone {device} failed: {e}")
        finally:
            mic.restore()
        return
    for tool in ("nvidia-smi", "ipmitool"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found.")
    if shutil.which("modprobe"):
        subprocess.run(["modprobe", "-a", "ipmi_devintf", "ipmi_si"], capture_output=True)
    server = read_server()
    if "fan_mean_rpm" not in server:
        sys.exit("No fan speeds found. Check: sudo ipmitool sdr type Fan")
    sensors = [name for name in server if name not in AVERAGED]
    try:
        gpu_query(args.gpu, GPU_EXTRA)
    except RuntimeError as e:  # a driver that does not know one of the fields
        print(f"Extra GPU columns left out: {e}")
        GPU_EXTRA.clear()
    *watts, persistence = gpu_query(args.gpu, ["power.limit", "power.min_limit",
                                               "power.max_limit", "persistence_mode"])
    original, lowest, highest = map(float, watts)
    limits = sorted(set(args.limits or [*range(int(lowest), int(highest), 10), highest]))
    bad = [w for w in limits if not lowest <= w <= highest]
    if bad:
        sys.exit(f"Outside the card's range of {lowest:g}-{highest:g} W: {bad}")

    steps = [("up", w) for w in limits]
    if args.both_ways:
        steps += [("down", w) for w in reversed(limits[:-1])]
    total = args.warmup + len(steps) * (args.settle + args.measure)
    folder = (args.out or Path(f"fan_calibration_{datetime.now():%Y%m%d_%H%M%S}")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Limits: {', '.join(f'{w:g}' for w in limits)} W{' and back down' if args.both_ways else ''}"
          f"\nThe prediction should run for at least {total:.0f} min."
          f"\nResults: {folder}\nSettings now: {original:g} W, persistence mode "
          f"{persistence}. They are put back at the end, also after Ctrl-C.\n")
    (folder / "original_settings.txt").write_text(
        f"power limit: {original:g} W\npersistence mode: {persistence}\n"
        f"restore by hand: sudo nvidia-smi -i {args.gpu} -pl {original:g}\n")

    def on_signal(signum, _frame):
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)  # a second Ctrl-C must not break the cleanup
        raise Stop(f"received {signal.Signals(signum).name}")
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)

    recorder = mic = problem = None
    restored = False
    try:
        if device and device != "none":
            mic = Microphone(device, args.clip)
            try:
                check_microphone(mic)
            except RuntimeError as e:
                print(f"Microphone {device} failed ({e}). Going on without sound.")
                mic.restore()
                mic = None
        else:
            print("No microphone, so no sound is recorded.")
        print()
        recorder = Recorder(folder, sensors, args, mic)
        snapshot(folder, "00_before")
        # Without persistence mode the limit is forgotten whenever the GPU is unused.
        set_persistence(args.gpu, "Enabled")
        if read_gpu(args.gpu)["gpu_util_pct"] >= BUSY_PCT:
            print("The GPU is already busy, so there will be no idle measurement.\n")
        else:
            print("GPU idle: recording the idle fan speed first.")
            recorder.wait_for_job()
            recorder.save_clip("00_idle")
        for n, (direction, watts) in enumerate(steps, 1):
            print(f"\nStep {n}/{len(steps)}: {watts:g} W ({direction})")
            set_limit(args.gpu, watts)
            recorder.hold(n, direction, "settle",
                          args.settle + (args.warmup if n == 1 else 0), watts)
            recorder.hold(n, direction, "measure", args.measure, watts)
            recorder.save_clip(f"{n:02d}_{direction}_{watts:g}W")
            snapshot(folder, f"{n:02d}_{direction}_{watts:g}W")
    except Exception as e:  # reported below, after the cleanup
        problem = e
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)  # do not interrupt the cleanup
        restored = restore(args.gpu, original, persistence)
        if mic:
            mic.restore()
        if recorder:
            recorder.file.close()

    snapshot(folder, "99_after")
    summary = summarise(recorder.rows, args) if recorder else []
    if summary:
        with open(folder / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        print_table(summary)
        plot(folder)
    if os.environ.get("SUDO_UID"):  # give the files to the user, not root
        for path in [folder, *folder.rglob("*")]:
            os.chown(path, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    if problem:
        print(f"\nStopped early: {problem}")
    if problem or not restored:
        sys.exit(1)


if __name__ == "__main__":
    main()