"""Demand fixtures: each arm's captures against the window reference.

The `demand` profile holds a fixture's camera (VOXEL_GI_SCENE=gi-canyon,
gi-cliff, gi-cavern, gi-caves or gi-torus) and captures at 5, 15 and 30 s.
VOXEL_GI_LAB_DEMAND picks the arm: unset (off), 1 (gi: the connector follows
GI's demand and BVW unloads out of view) or window (every chunk within the
spawning distance spawned up front, nothing unloaded: the reference). Each
run's captures are compared with the window run's at the same time, as mean
FLIP and display luminance ratio. Pass a second window run to see the
reference's own noise. Pages are the most GI held; MB its packed geometry at
the end; coverage the share of world-cache faces with a sample.

Usage: PYTHONPATH=target/perceptual-python python tools/demand_quality.py
    WINDOW label=RUN [label=RUN ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from view_cache_quality import compare, image

CAPTURES = ["demand-5s", "demand-15s", "demand-30s"]


def check(run):
    report = json.loads((run / "report.json").read_text())
    assert report["status"] == "completed" and report["profile"] == "demand", run
    assert report["capture_mode"] == "offscreen", run
    assert all(c["target_valid"] and c["varied"] and c["width"] == 2560 and c["height"] == 1440
               for c in report["capture_windows"]), run
    return report


def main():
    window = Path(sys.argv[1])
    reference = check(window)
    assert reference["demand"] == "window", f"{window} is the {reference['demand']} arm"
    print(f"{reference['scene']}: FLIP / luminance against {window.name} at "
          + ", ".join(c.removeprefix("demand-") for c in CAPTURES))
    print(f"{'':10} {'arm':7} {'pages':>6} {'MB':>6} {'coverage':>8}"
          + "".join(f"{c.removeprefix('demand-'):>17}" for c in CAPTURES))
    for argument in sys.argv[2:]:
        label, run = argument.split("=", 1)
        run = Path(run)
        report = check(run)
        assert report["scene"] == reference["scene"], f"{run} is {report['scene']}"
        cells = []
        for name in CAPTURES:
            score = compare(image(run / f"{name}.png"), image(window / f"{name}.png"))
            cells.append(f"{score['flip_mean']:.4f}/{score['display_luminance_ratio']:.3f}")
        print(f"{label:10} {report['demand']:7} {report['max_loaded_pages']:>6} "
              f"{report['packed_geometry_bytes'] / 1e6:>6.2f} {report['coverage']:>8.3f}"
              + "".join(f"{cell:>17}" for cell in cells))


if __name__ == "__main__":
    main()
