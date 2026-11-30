"""Video tests (handbook T05, T06): MOG2 + Farneback motion and ByteTrack tracking.

Every clip-based test runs once per entry in CLIPS. Saves annotated / flow / mask videos,
stills and per-frame records to outputs/video/<clip>/, and prints the track IDs that
persist across frames plus how much of the frame MOG2 marks as foreground.

- sample_video_2.mp4: fixed camera, people walking through (the demo clip).
- sample_video.mp4: handheld walking video; the camera moves throughout, so background
  subtraction also responds to camera motion. Kept for comparison.

Run:  python -m pytest tests/test_video.py -v -s
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from modules.motion import MotionAnalyzer  # noqa: E402
from modules.object_detection import ObjectDetector  # noqa: E402
from modules.preprocessing import preprocess  # noqa: E402
from modules.tracking import ObjectTracker  # noqa: E402
from pipeline import empty_frame_record  # noqa: E402
from utils.drawing import draw_motion_regions, draw_tracks  # noqa: E402
from utils.io_utils import VideoWriter, iter_video_frames, video_info  # noqa: E402

BASE = Config()
N_FRAMES = 150  # sampled frames per clip (x frame_stride 2)
TRAIL_LEN = 30
# (file, start second). Starts were measured: the busiest stretch (most people) for the
# fixed camera; the calmest camera stretch (least global flow) for the handheld video.
CLIPS = [("sample_video_2.mp4", 17.0), ("sample_video.mp4", 165.0)]


def clip(cfg: Config):
    return iter_video_frames(cfg.sample_video, cfg.frame_stride, N_FRAMES, cfg.video_start_sec)


@pytest.fixture(scope="module")
def tracker() -> ObjectTracker:
    return ObjectTracker(BASE)


@pytest.fixture(scope="module", params=CLIPS, ids=[Path(c[0]).stem for c in CLIPS])
def run(request, tracker):
    """Process one clip once: motion + tracking per frame, write videos, collect records."""
    name, start = request.param
    cfg = replace(BASE, sample_video=BASE.assets_dir / name, video_start_sec=start)
    if not cfg.sample_video.is_file():
        pytest.skip(f"missing {cfg.sample_video}")
    out_dir = BASE.outputs_dir / "video" / Path(name).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    tracker.reset()
    motion = MotionAnalyzer(cfg)
    subtractor_id = id(motion.subtractor)
    out_fps = video_info(cfg.sample_video)["fps"] / cfg.frame_stride
    records, masks_ok, trails, first = [], True, defaultdict(list), {}
    paths = {k: out_dir / f"{k}.mp4" for k in ("annotated", "flow", "mask")}
    with VideoWriter(paths["annotated"], out_fps) as va, VideoWriter(paths["flow"], out_fps) as vf, \
            VideoWriter(paths["mask"], out_fps) as vm:
        for k, (idx, ts, raw) in enumerate(clip(cfg)):
            pre = preprocess(raw, cfg)
            frame, gray = pre["resized"], pre["gray"]
            before = frame.copy()
            m = motion.process(frame, gray)
            dets = tracker.track(frame)
            assert np.array_equal(frame, before), "a module modified the input frame"
            if k == 0:
                first = {"frame": frame.copy(), "gray": gray.copy()}
            masks_ok &= set(np.unique(m["mask"])) <= {0, 255}

            for d in dets:
                if d["track_id"] is not None:
                    trails[d["track_id"]].append(((d["x1"] + d["x2"]) // 2, (d["y1"] + d["y2"]) // 2))
                    trails[d["track_id"]] = trails[d["track_id"]][-TRAIL_LEN:]
            live = {d["track_id"]: trails[d["track_id"]] for d in dets if d["track_id"] is not None}
            annotated = draw_motion_regions(draw_tracks(frame, dets, live), m["motion_regions"])
            va.write(annotated)
            vf.write(m["flow_vis"])
            vm.write(cv2.cvtColor(m["mask"], cv2.COLOR_GRAY2BGR))
            if k == N_FRAMES // 2:
                cv2.imwrite(str(out_dir / "still_annotated.jpg"), annotated)
                cv2.imwrite(str(out_dir / "still_flow.jpg"), m["flow_vis"])
                cv2.imwrite(str(out_dir / "still_mask.png"), m["mask"])

            rec = empty_frame_record(idx, ts)
            rec["detections"] = dets
            rec["motion_regions"] = m["motion_regions"]
            rec["metrics"] = {"foreground_ratio": m["foreground_ratio"], "mean_flow": m["mean_flow"],
                              "is_first_frame": m["is_first_frame"], "track_count": len(dets)}
            records.append(rec)
    (out_dir / "records.json").write_text(json.dumps(records, indent=1))
    return {"name": Path(name).stem, "cfg": cfg, "out": out_dir, "records": records, "first": first,
            "motion": motion, "subtractor_id": subtractor_id, "masks_ok": masks_ok, "paths": paths,
            "frames_written": va.frames_written}


# --- reading ----------------------------------------------------------------

def test_iter_video_frames_stride_and_timestamps():
    info = video_info(BASE.sample_video)
    items = list(iter_video_frames(BASE.sample_video, 3, 5, 10.0))
    start = round(10.0 * info["fps"])
    assert [i for i, _, _ in items] == [start + 3 * n for n in range(5)]
    assert items[1][1] == pytest.approx((start + 3) / info["fps"], abs=1e-3)
    assert all(f.shape == (info["height"], info["width"], 3) for _, _, f in items)


# --- T05 motion ---------------------------------------------------------------

def test_motion_first_frame_has_no_motion_or_flow(run):
    frame, gray = run["first"]["frame"], run["first"]["gray"]
    m = MotionAnalyzer(run["cfg"]).process(frame, gray)
    assert m["is_first_frame"] and m["motion_regions"] == []
    assert not m["mask"].any() and m["flow"] is None
    assert np.array_equal(m["flow_vis"], frame) and m["flow_vis"] is not frame


def test_motion_regions_and_mask(run):
    recs = run["records"]
    assert recs[0]["motion_regions"] == [] and recs[0]["metrics"]["is_first_frame"]
    later = recs[1:]
    with_motion = sum(bool(r["motion_regions"]) for r in later)
    assert with_motion >= 0.5 * len(later), f"motion found in only {with_motion}/{len(later)} frames"
    h, w = run["first"]["gray"].shape
    for r in later:
        for reg in r["motion_regions"]:
            assert set(reg) == {"x1", "y1", "x2", "y2", "area"}
            assert all(type(v) is int for v in reg.values())
            assert reg["area"] >= run["cfg"].motion_min_area
            assert 0 <= reg["x1"] < reg["x2"] <= w and 0 <= reg["y1"] < reg["y2"] <= h
    assert run["masks_ok"], "mask must be binary 0/255 (MOG2 shadows removed)"
    assert any(r["metrics"]["mean_flow"] > 0 for r in later)
    json.dumps(recs)

    fg = np.array([r["metrics"]["foreground_ratio"] for r in later])
    flow = np.array([r["metrics"]["mean_flow"] for r in later])
    nreg = np.array([len(r["motion_regions"]) for r in later])
    print(f"\n[{run['name']}] foreground: median {np.median(fg):.1%}, p90 {np.percentile(fg, 90):.1%} of frame | "
          f"regions/frame: median {np.median(nreg):.0f} | mean flow: median {np.median(flow):.2f} px/frame | "
          f"frames with motion: {with_motion}/{len(later)}")


def test_mog2_persists_across_frames(run):
    motion = run["motion"]
    assert id(motion.subtractor) == run["subtractor_id"], "background model was recreated mid-video"
    assert motion.frames_seen == len(run["records"])


def test_flow_in_displayed_coordinates(run):
    gray = run["first"]["gray"]
    mo = MotionAnalyzer(run["cfg"])
    mo.process(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), gray)
    shifted = np.roll(gray, 4, axis=1)  # whole image moves 4 px right
    m = mo.process(cv2.cvtColor(shifted, cv2.COLOR_GRAY2BGR), shifted)
    assert m["flow"].shape == (*gray.shape, 2)
    dx = np.median(m["flow"][40:-40, 40:-40, 0])
    assert dx == pytest.approx(4.0, abs=0.75), "flow must be scaled back to displayed-frame pixels"


def test_motion_size_change_needs_reset(run):
    frame, gray = run["first"]["frame"], run["first"]["gray"]
    mo = MotionAnalyzer(run["cfg"])
    mo.process(frame, gray)
    small = cv2.resize(frame, (320, 180))
    with pytest.raises(ValueError, match="motion.*reset"):
        mo.process(small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    old = mo.subtractor
    mo.reset()
    assert mo.subtractor is not old and mo.prev_gray is None
    assert mo.process(small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))["is_first_frame"]


# --- T06 tracking -------------------------------------------------------------

def test_tracker_has_own_yolo_instance(tracker):
    detector = ObjectDetector(BASE)
    assert tracker.model is not detector.model


def test_track_ids_persist(run):
    seen = defaultdict(list)
    for k, r in enumerate(run["records"]):
        for d in r["detections"]:
            assert set(d) == {"class_name", "confidence", "x1", "y1", "x2", "y2", "track_id"}
            assert d["track_id"] is None or type(d["track_id"]) is int
            if d["track_id"] is not None:
                seen[d["track_id"]].append((k, d["class_name"]))
    assert seen, "no track IDs assigned"
    lifetimes = sorted(seen.items(), key=lambda kv: len(kv[1]), reverse=True)

    cfg = run["cfg"]
    print(f"\n[{run['name']}] Tracked {len(seen)} IDs over {len(run['records'])} sampled frames "
          f"(stride {cfg.frame_stride}, from {cfg.video_start_sec:.0f}s). Longest-lived:")
    print("  id   class     frames  first-last  continuity")
    for tid, hits in lifetimes[:10]:
        frames = [k for k, _ in hits]
        span = frames[-1] - frames[0] + 1
        cls = max({c for _, c in hits}, key=[c for _, c in hits].count)
        print(f"  #{tid:<3} {cls:<9} {len(frames):>6}  {frames[0]:>4}-{frames[-1]:<4}  {len(frames) / span:.0%}")
    summary = [{"track_id": tid, "frames": len(h), "first": h[0][0], "last": h[-1][0],
                "classes": sorted({c for _, c in h})} for tid, h in lifetimes]
    (run["out"] / "track_summary.json").write_text(json.dumps(summary, indent=1))

    assert len(lifetimes[0][1]) >= 30, f"longest track only {len(lifetimes[0][1])} frames"
    assert sum(len(h) >= 30 for _, h in lifetimes) >= 2, "expected several IDs to persist 30+ sampled frames"


def test_tracker_reset_restarts_ids(tracker, run):
    first_ids = sorted(d["track_id"] for d in run["records"][0]["detections"] if d["track_id"] is not None)
    tracker.reset()
    assert tracker.frames_tracked == 0
    _, _, raw = next(iter(clip(run["cfg"])))
    dets = tracker.track(preprocess(raw, run["cfg"])["resized"])
    again = sorted(d["track_id"] for d in dets if d["track_id"] is not None)
    assert again == first_ids and (not again or again[0] == 1), "IDs should restart at 1 after reset()"
    tracker.reset()


def test_rejects_bad_frame(tracker):
    with pytest.raises(ValueError, match="tracking"):
        tracker.track(np.zeros((10, 10), np.uint8))


# --- saved evidence -----------------------------------------------------------

def test_videos_written(run):
    h, w = run["first"]["gray"].shape
    for name, path in run["paths"].items():
        assert path.is_file() and path.stat().st_size > 10_000, name
        info = video_info(path)
        assert (info["width"], info["height"]) == (w, h), name
        assert abs(info["frame_count"] - run["frames_written"]) <= 1, name
    for still in ("still_annotated.jpg", "still_flow.jpg", "still_mask.png"):
        assert (run["out"] / still).is_file()
    print(f"\n[{run['name']}] Saved {run['frames_written']} frames each to: "
          + ", ".join(str(p.relative_to(BASE.project_root)) for p in run["paths"].values()))
