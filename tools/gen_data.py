"""
CANGuard - synthetic automotive telemetry generator.

Produces CAN-bus style frames with five signals plus a ground-truth label.
Three physical fault signatures are injected so the classifier has to learn
*combinations* of signals, not single thresholds:

  0: coolant drift        -> temperature creeps just past the healthy band
  1: rail sag under load  -> voltage drops while the engine is at high RPM
  2: signal implausibility -> road speed impossible for the reported RPM

The faults are deliberately subtle: every one of them is partly inside the
normal range of its own signal, so no single-signal threshold catches it.
A detector has to look at the *combination* of signals. That is what makes
this a learning problem instead of an if-statement.

Run:  python3 tools/gen_data.py
"""

import csv
import os
import random

random.seed(42)

FEATURES = [
    "engine_rpm",
    "vehicle_speed_kph",
    "coolant_temp_c",
    "battery_voltage_v",
    "throttle_pct",
]


def normal_frame():
    """A plausible healthy frame: RPM, speed and load move together."""
    throttle = random.uniform(0.0, 60.0)
    rpm = 850.0 + throttle * 32.0 + random.gauss(0.0, 120.0)
    speed = max(0.0, rpm / 38.0 + random.gauss(0.0, 4.0))
    coolant = 82.0 + throttle * 0.12 + random.gauss(0.0, 2.0)
    voltage = 14.1 - 0.0002 * rpm + random.gauss(0.0, 0.12)
    return [rpm, speed, coolant, voltage, throttle]


def anomaly_frame(kind):
    frame = normal_frame()
    if kind == 0:                       # coolant drift: overlaps the hot end
        frame[2] = random.uniform(90.0, 98.0)
    elif kind == 1:                     # rail sag while the engine is loaded
        frame[0] = random.uniform(2400.0, 3200.0)   # high RPM -> high charging
        frame[3] = random.uniform(12.4, 13.3)        # ...but voltage is low
    else:                               # speed impossible for this RPM
        frame[1] = max(0.0, frame[0] / 38.0 * random.uniform(2.2, 2.9))
    return frame


def write_csv(path, n_normal, n_anomaly):
    rows = [(normal_frame(), 0) for _ in range(n_normal)]
    rows += [(anomaly_frame(i % 3), 1) for i in range(n_anomaly)]
    random.shuffle(rows)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FEATURES + ["label"])
        for feats, label in rows:
            writer.writerow(["%.3f" % v for v in feats] + [label])
    print("wrote %s (%d frames, %d anomalies)" % (path, len(rows), n_anomaly))


if __name__ == "__main__":
    write_csv("data/train.csv", n_normal=2400, n_anomaly=400)
    write_csv("data/test.csv", n_normal=600, n_anomaly=150)
