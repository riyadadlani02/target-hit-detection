"""Self-check: synthetic camouflage target that sways, bends and vibrates, under changing light.

    python test_target_hits.py              # run the checks
    python test_target_hits.py demo.mp4     # also save the sequence, to try target_hits.py on it
"""
import sys

import cv2
import numpy as np

from target_hits import DEFAULTS, Calib, HitDetector, HoleOutliner, straighten

FW, FH = 1280, 960
SHEET = np.float32([[0, 0], [600, 0], [600, 800], [0, 800]])
BASE = np.float32([[380, 90], [930, 110], [910, 860], [400, 850]])  # sheet seen with mild perspective
# seen by a camera at the target's base, 1 m below the ring centre and 55 cm out, looking up, mounted upside down
OBLIQUE = np.float32([[958, 694], [322, 694], [46, 117], [1234, 117]])


def figure_mask():
    fig = np.zeros((800, 600), np.uint8)
    cv2.ellipse(fig, (300, 470), (190, 290), 0, 0, 360, 255, -1)  # body
    cv2.circle(fig, (300, 140), 75, 255, -1)                         # head
    return fig


def figure_outline(base=BASE):
    """The figure's edge in setup-image pixels, as an operator would click it round."""
    c = max(cv2.findContours(figure_mask(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2, True).astype(np.float32)
    return cv2.perspectiveTransform(c, cv2.getPerspectiveTransform(SHEET, base)).reshape(-1, 2).tolist()


FIG11 = {"rings_cm": [[8, 4], [16, 3], [24, 2], [32, 1]], "outside_score": 0, "figure_score": 1,
         "head": {"radius_cm": 10, "score": 5}}


def calibration():
    """What an operator's setup clicks give for the simulated target (rings: 10 sheet px per cm)."""
    H0 = cv2.getPerspectiveTransform(SHEET, BASE)
    clicks = [[300, 420], [300, 260], [460, 420], [300, 580], [140, 420], [300, 140]]  # centre, T R B L, head
    pts = cv2.perspectiveTransform(np.float32([clicks]), H0)[0]
    return {"roi": [405, 115, 500, 720], "points": pts.tolist(), "figure": figure_outline()}


def oblique_calibration():
    """An operator's setup clicks on the oblique picture: the middle of the small ring as it looks, the
    top / right / bottom / left of the outer ring's ellipse on screen, and the head."""
    H0 = cv2.getPerspectiveTransform(SHEET, OBLIQUE)
    a = np.linspace(0, 2 * np.pi, 720)
    ring = lambda r: cv2.perspectiveTransform(np.float32([np.c_[300 + r * np.cos(a), 420 + r * np.sin(a)]]), H0)[0]
    inner, outer = ring(40), ring(160)
    pts = [(inner.min(0) + inner.max(0)) / 2, outer[outer[:, 1].argmin()], outer[outer[:, 0].argmax()],
           outer[outer[:, 1].argmax()], outer[outer[:, 0].argmin()],
           cv2.perspectiveTransform(np.float32([[[300, 140]]]), H0)[0, 0]]
    return {"roi": [300, 120, 680, 570], "points": np.float32(pts).tolist(), "figure": figure_outline(OBLIQUE)}


def make_sheet(rng):
    sheet = np.full((800, 600), 235, np.float32)
    n1 = cv2.GaussianBlur(rng.standard_normal((800, 600)).astype(np.float32), (0, 0), 10)
    n2 = cv2.GaussianBlur(rng.standard_normal((800, 600)).astype(np.float32), (0, 0), 3)
    level = np.digitize(n1 / n1.std(), [-0.7, 0, 0.7])
    camo = np.float32([55, 95, 140, 185])[level] + 12 * n2 / n2.std()
    fig = figure_mask()
    sheet[fig > 0] = camo[fig > 0]
    for r in (40, 80, 120, 160):
        cv2.circle(sheet, (300, 420), r, 245, 2, cv2.LINE_AA)
    return sheet, level


def scenario(base=BASE):
    """Returns the setup picture, the frames, and where each session's holes are in the setup picture."""
    rng = np.random.default_rng(7)
    sheet, level = make_sheet(rng)
    bg = (90 + 40 * cv2.GaussianBlur(rng.standard_normal((FH, FW)).astype(np.float32), (0, 0), 2)).clip(0, 255)
    def spot(lvl, ys=range(300, 540, 7), ok=lambda x, y: True, half=8):  # a point on one camouflage tone
        return next((x, y) for y in ys for x in range(180, 420, 7)
                    if ok(x, y) and (level[y - half:y + half + 1, x - half:x + half + 1] == lvl).all())
    on_body = lambda x, y: (x - 300) ** 2 + (y - 420) ** 2 > 175 ** 2 and \
        ((x - 300) / 190) ** 2 + ((y - 470) / 290) ** 2 < 0.8  # outside the rings, well inside the figure
    # a hole needs contrast against the print right around it; same-tone holes are invisible to any camera
    dark = spot(0, range(270, 571, 3), half=12)  # room for two overlapping holes on one tone
    shots = {20: ((520, 120), 30), 80: (spot(2), 30), 160: (dark, 215),  # session 1: off figure, rings
             185: ((dark[0] + 7, dark[1]), 215),  # a second shot overlapping the 160 hole
             230: (spot(3, range(600, 740, 7), on_body), 30), 262: ((360, 330), 30),  # session 2: figure, ring
             278: (spot(0, range(330, 600, 7), lambda x, y: x > 300), 215),  # seen twice before a lasting hard shadow...
             300: ((480, 650), 30)}  # ...and one made while that shadow stops frames being judged
    shade = np.where(np.arange(600) < 150, 0.5, 1.0).astype(np.float32)  # cast by the sheet's own frame
    xs, ys = np.meshgrid(np.arange(FW, dtype=np.float32), np.arange(FH, dtype=np.float32))

    def render(t, corners, shake):
        H = cv2.getPerspectiveTransform(SHEET, corners)
        warped = cv2.warpPerspective(sheet * shade if t >= 280 else sheet, H, (FW, FH))
        inside = cv2.warpPerspective(np.ones_like(sheet), H, (FW, FH)) > 0.5
        img = np.where(inside, warped, bg)
        bend = 1.5 * np.sin(ys / 50 + 0.3 * t)  # flex sheet bending: not a homography
        img = cv2.remap(img, xs + bend, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if t in (45, 46):  # a bird crosses the target
            cv2.ellipse(img, (600 + 40 * (t - 45), 500), (9, 5), 20, 0, 360, 20, -1)
        if t in (170, 171):  # a glint
            cv2.circle(img, (700, 300), 3, 255, -1)
        gain = (1 + 0.15 * np.sin(0.05 * t)) * (0.55 if t >= 60 else 1.0)  # sudden cloud at t=60
        img = img * gain * (1 + 0.25 * (xs - FW / 2) / FW * np.sin(0.02 * t))
        if 110 <= t < 150:  # a soft shadow sweeps across
            edge = 300 + 20 * (t - 110)
            img *= 1 - 0.4 / (1 + np.exp(-(xs - edge) / 15))
        if shake:
            img = cv2.filter2D(img, -1, np.ones((1, 9), np.float32) / 9)
        return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

    master = render(0, base, False)
    H0 = cv2.getPerspectiveTransform(SHEET, base)
    truth = {1: [], 2: []}
    frames = []
    for t in range(380):
        if t in shots:
            (x, y), val = shots[t]
            cv2.circle(sheet, (x, y), 4, val, -1)
            truth[1 if t < 200 else 2].append(cv2.perspectiveTransform(np.float32([[[x, y]]]), H0)[0, 0])
        shake = 80 <= t < 88 or 262 <= t < 270
        amp = 15 if shake else 4
        move = np.float32([amp * np.sin(0.7 * t), 0.75 * amp * np.cos(0.5 * t)]) + rng.normal(0, 1, 2)
        corners = base + move + rng.normal(0, 1, (4, 2)).astype(np.float32)
        frames.append(render(t, corners.astype(np.float32), shake))
    return master, frames, truth


def matches(hits, truth, tol=4.0):
    got = [np.float32([h["x"], h["y"]]) for h in hits]
    return len(got) == len(truth) and all(min(np.hypot(*(g - p)) for g in got) <= tol for p in truth)


def nearest(hits, p):
    return min(hits, key=lambda h: np.hypot(h["x"] - p[0], h["y"] - p[1]))


def test_detector(video=None, outliner=None):
    master, frames, truth = scenario()
    det = HitDetector(master, (405, 115, 500, 720), outliner=outliner)
    if video:
        out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (FW, FH))
        for f in [master] * 25 + frames:
            out.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        out.release()
    statuses = []
    for t, f in enumerate(frames):
        if t == 200:
            first = list(det.hits)
            det.reset()
        det.process(f)
        statuses.append(det.status)
    print("session 1 hits:", [(round(h["x"]), round(h["y"])) for h in first])
    print("session 2 hits:", [(round(h["x"]), round(h["y"])) for h in det.hits])
    print("truth:", {k: [tuple(np.round(p).astype(int)) for p in v] for k, v in truth.items()})
    print("frame statuses:", {s: statuses.count(s) for s in set(statuses)})
    assert matches(first, truth[1]), "session 1: missed or false hits"
    assert matches(det.hits, truth[2]), "reset: old holes must not return, new ones must be found"
    c = calibration()
    cal = Calib(c["points"], FIG11, c["figure"])
    scored = [cal.score(h) for h in first + det.hits]
    print("scored:", scored)
    regions = [r for _, r in scored]
    assert regions[0] == "OUT" and regions[4] == "FIGURE", regions  # off the figure; on it, outside the rings
    assert all(r.endswith("cm") for r in regions[1:4] + regions[5:6]), regions
    want = [cal.score(dict(x=p[0], y=p[1], r=3.7))[1] for p in truth[1] + truth[2]]
    got = [cal.score(nearest(first, p) if k < len(truth[1]) else nearest(det.hits, p))[1]
           for k, p in enumerate(truth[1] + truth[2])]
    assert got == want, (got, want)  # every hole scores where the real hole is
    assert statuses[-1] == "LIVE", statuses[-1]  # judging again after the re-learn
    return first + det.hits


def test_with_sam():
    """Same scenario with Meta SAM 2.1 outlining each hole: identical hits and scores, centres within 2 px
    (~2 mm on the target; worst measured 1.42 px)."""
    try:
        outliner = HoleOutliner(DEFAULTS["sam_model"])
    except Exception as e:  # torch/transformers missing or model not downloadable here
        print(f"SKIPPED SAM 2.1 check: {e}")
        return
    hits = test_detector(outliner=outliner)
    truth = scenario()[2]
    for p in truth[1] + truth[2]:
        assert min(np.hypot(h["x"] - p[0], h["y"] - p[1]) for h in hits) <= 2.0, "SAM moved a hole centre"
    assert all(h["outline"] == "sam" for h in hits), [h["outline"] for h in hits]


def test_oblique_camera():
    """A camera at the target's base looks up at it, upside down: rings show as ellipses half as tall as wide,
    and the head is at the bottom of the picture. Each frame is straightened square-on to the sheet before
    detection: every hole is found, and placed within 4 mm of where it is on the sheet."""
    master, frames, truth = scenario(OBLIQUE)
    c = oblique_calibration()
    cal, det, _ = straighten(c, master, FIG11, DEFAULTS)
    clicks = Calib(c["points"], FIG11)  # the clicks alone, for comparison
    for t, f in enumerate(frames):
        if t == 200:
            first = list(det.hits)
            det.reset()
        det.process(f)
    to_sheet = np.linalg.inv(cv2.getPerspectiveTransform(SHEET, OBLIQUE))
    for hits, want in ((first, truth[1]), (det.hits, truth[2])):
        want_cm = (cv2.perspectiveTransform(np.float32([want]), to_sheet)[0] - (300, 420)) / 10
        got_cm = np.float32([cal.cm(h["x"], h["y"]) for h in hits])
        err = [np.hypot(*(got_cm - w).T).min() * 10 if len(hits) else np.inf for w in want_cm]
        click_err = [np.hypot(*(clicks.cm(*p) - w)) * 10 for p, w in zip(want, want_cm)]
        print(f"oblique: {len(hits)} hits for {len(want)} holes, placed within {np.round(err, 1)} mm "
              f"(clicks alone: {np.round(click_err, 1)} mm)")
        assert len(hits) == len(want) and max(err) <= 4.0, "oblique camera: missed, false or misplaced hits"
    print(f"oblique: rings fitted to {cal.fit_mm:.1f} mm, head at {np.round(cal.head_cm, 1)} cm (drawn at 0, -28)")
    assert cal.fit_mm < 1.0 and np.hypot(*(cal.head_cm - (0, -28))) < 0.4


def test_scoring():
    tgt = {"rings_cm": [[8, 4], [16, 3], [24, 2], [32, 1]], "outside_score": 0,
           "head": {"radius_cm": 10, "score": 5}}
    # 40 px = 16 cm (outer ring radius) -> 2.5 px/cm; head clicked at 40 cm above the centre
    cal = Calib([(100, 100), (100, 60), (140, 100), (100, 140), (60, 100), (100, 0)], tgt)
    assert cal.score(dict(x=100, y=100, r=1))[0] == 4
    assert cal.score(dict(x=100 + 2.5 * 13, y=100, r=0))[0] == 1
    assert cal.score(dict(x=100 + 2.5 * 12.5, y=100, r=2.5))[0] == 2  # hole touching the line scores higher
    assert cal.score(dict(x=100 + 2.5 * 17, y=100, r=0)) == (0, "OUT")
    assert cal.score(dict(x=100, y=5, r=1)) == (5, "HEAD")
    assert abs(cal.group_cm([dict(x=100, y=100), dict(x=110, y=100)]) - 4.0) < 1e-3
    # with the figure traced: a hit on the figure outside the rings scores figure_score
    fig = Calib([(100, 100), (100, 60), (140, 100), (100, 140), (60, 100), (100, 0)], {**tgt, "figure_score": 1},
                [(30, 30), (170, 30), (170, 220), (30, 220)])
    assert fig.score(dict(x=100 + 2.5 * 17, y=100, r=0)) == (1, "FIGURE")
    assert fig.score(dict(x=172, y=100, r=3)) == (1, "FIGURE")   # hole touching the figure's edge counts
    assert fig.score(dict(x=176, y=100, r=3)) == (0, "OUT")
    assert fig.score(dict(x=100, y=100, r=1))[0] == 4 and fig.score(dict(x=100, y=5, r=1))[0] == 5


if __name__ == "__main__":
    test_scoring()
    test_detector(sys.argv[1] if len(sys.argv) > 1 else None)
    test_oblique_camera()
    test_with_sam()
    print("ALL CHECKS PASSED")
