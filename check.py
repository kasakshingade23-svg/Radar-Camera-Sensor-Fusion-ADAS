"""Deterministic geometry and warning checks. No external packages."""
from math import atan2, hypot
from fusion import project, associate, WarningMonitor

def fixture(x, y):
    hits = [project(hypot(x, y+d), atan2(y+d, x), 0) for d in (-0.2, 0, 0.2)]
    u, v = hits[1][:2]
    return (u-12, v-20, u+12, v+20), hits

def run():
    for mode in ('closing', 'matched speed', 'adjacent only'):
        monitor = WarningMonitor()
        alarms = []
        for frame in range(41):
            time = frame / 10
            objects = [fixture(9, 3.6)]
            distance = 30-5*time if mode == 'closing' else 20
            if mode != 'adjacent only':
                objects.append(fixture(distance, 0))
            estimates = associate([o[0] for o in objects], sum((o[1] for o in objects), []))
            measured, ttc, alarm = monitor.update(time, estimates)
            if mode != 'adjacent only':
                assert abs(measured-distance) < 1e-6
            if alarm:
                alarms.append(time)
        if mode == 'closing':
            assert abs(alarms[0]-3) <= 0.11
        else:
            assert not alarms
        print(f'PASS {mode}: first alert {alarms[0] if alarms else "none"}')
if __name__ == '__main__':
    run()
