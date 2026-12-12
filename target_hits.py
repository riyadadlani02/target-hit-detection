#!/usr/bin/env python3
"""Camera hit detection and scoring for range targets (Fig 11 / Fig 12), multi-lane.

    pip install opencv-python numpy pillow torch torchvision transformers
    python master_control.py lanes.json      (the operator console; this file is its detector)

Each confirmed hole is outlined by Meta's SAM 2.1 (Apache-2.0, downloaded from Hugging Face on
first run; set "sam_model" to a local folder for an offline range PC, or null to switch it off).

Setup (Setup button, once per lane): drag a box just INSIDE the target sheet, then click the
ring CENTRE, the TOP, RIGHT, BOTTOM and LEFT of the outer ring as they look on screen, and the
HEAD centre; then click all round the edge of the figure and press Done.

The camera may look at the target from any angle, even from the target's base looking up, and
may be upside down. Setup fits the printed rings themselves (the clicks only start the fit), and
every frame is straightened square-on to the sheet, head up, before detection and scoring.

Scoring, per hit, by where it lands (a hole touching a line takes the higher score):
head -> rings (inner scores most) -> rest of the figure ("figure_score") -> off the figure ("outside_score").

Why it does not false-trigger when the target sways, vibrates or the light changes:
  * every frame is registered onto the target itself (ORB + RANSAC homography),
    so sway, vibration and even a bumped camera land in one fixed target frame;
  * lighting is divided out (image / its own blur) and the change threshold is
    set from each frame's measured noise;
  * a change must beat the reference's darkest/brightest pixel within a few px,
    be hole-sized and round, survive a local re-alignment check and persist for
    several frames before it counts;
  * blurred, mis-registered or occluded frames are skipped; a lasting lighting
    change re-learns the reference without losing the hits already scored.
Reset clears the hits and re-learns the target, so detection starts from zero.
"""
import copy
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {
    "process_width": 1280,  # frames are scaled to this width before processing
    "orb_features": 3000,
    "min_inliers": 30,      # registration must be backed by this many feature matches
    "ransac_px": 3.0,
    "illum_sigma_px": 15,   # lighting is divided out above this scale (keep > hole size)
    "envelope_px": 2,       # leftover misalignment tolerated per frame
    "z_thresh": 6.0,        # change threshold, in units of the frame's measured noise
    "min_contrast": 0.15,   # ...but never below this fraction of local brightness
    "polarity": "both",     # dark | bright | both: how a hole looks against the print
    "hole_mm": [4, 16],     # accepted hole diameter once the lane is calibrated
    "hole_px": [3, 25],     # accepted hole diameter before calibration
    "view_max_px": 1_000_000,  # the straightened view of the target is at most this many pixels
    "confirm_frames": 5,    # sightings needed before a hit is reported
    "max_missed": 2,        # sightings a pending hole may miss before it is dropped
    "track_px": 4,
    "blur_ratio": 0.5,      # skip frames less sharp than this x the reference
    "max_changed": 0.01,    # skip frames where more than this fraction of the target changed
    "relearn_frames": 60,   # ...and re-learn the reference if that lasts this many frames
    "ref_frames": 7,        # frames averaged when (re)learning the reference
    "refresh_frames": 150,  # refresh the reference this often while nothing is pending
    "sam_model": "facebook/sam2.1-hiera-tiny",  # hole outliner: Hugging Face id, local folder, or null
}
VERIFY_HALF = 20            # half-size of the patch used for local re-alignment
BEND_TILE = 64              # tile size for following sheet bending


class HoleOutliner:
    """Meta SAM 2.1 traces the outline of a confirmed hole, for its centre and size.

    It is shown the change map (the new hole alone on black), not the raw frame: on the raw
    frame SAM merges a hole with any dark camouflage patch or ring line it touches. SAM 2 has
    no notion of "hole", so it only measures; deciding what is a hit stays with the change detector.
    """
    # ponytail: on clean synthetic holes SAM measured ~1 px wider than truth; judge it on real torn holes

    def __init__(self, model_id):
        import torch
        from transformers import Sam2Model, Sam2Processor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.proc = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).eval().to(self.dev)
        self.lock = threading.Lock()  # one model shared by every lane

    def outline(self, change, cx, cy, r, blob):
        """change: change-map crop in threshold units (1 = threshold); (cx, cy, r): the hole as the
        change detector sees it; blob: its change pixels. Returns SAM's mask that best agrees with blob, or None."""
        img = np.clip(change * 128, 0, 255).astype(np.uint8)
        b = 2 * r + 3
        inp = self.proc(images=np.dstack([img] * 3), input_points=[[[[cx, cy]]]], input_labels=[[[1]]],
                        input_boxes=[[[cx - b, cy - b, cx + b, cy + b]]], return_tensors="pt")
        with self.lock, self.torch.inference_mode():
            out = self.model(**{k: v.to(self.dev) if hasattr(v, "to") else v for k, v in inp.items()})
        masks = self.proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][0].numpy()
        agree = [(m & blob).sum() / max(1, (m | blob).sum()) for m in masks]
        k = int(np.argmax(agree))
        return masks[k] if agree[k] >= 0.3 else None


class HitDetector:
    """Finds new holes in a target. Works inside the setup box; reports setup-image ("master") pixels."""

    def __init__(self, master, roi, cfg=None, hole_px=None, outliner=None, view=None):
        """roi: the box drawn on the setup picture. view: (3x3, (w, h)) maps setup-picture pixels into the
        picture the detector works in, such as the target straightened square-on for an oblique camera; every
        frame is registered straight into it, and hits are reported in its pixels. Default: the box itself."""
        self.c = {**DEFAULTS, **(cfg or {})}
        self.outliner = outliner
        x, y, w, h = (int(v) for v in roi)
        box = np.zeros(master.shape, np.uint8)
        box[y:y + h, x:x + w] = 255
        m = int(0.2 * max(w, h))  # frames are searched for the target in the box and room to sway round it,
        self.look = np.zeros(master.shape, np.uint8)  # not in the scenery beyond, which can steal every feature
        self.look[max(0, y - m):y + h + m, max(0, x - m):x + w + m] = 255
        self.M, (w, h) = view or (np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]]), (w, h))
        self.origin, self.size = np.float32([0, 0] if view else [x, y]), (w, h)
        dmin, dmax = hole_px or self.c["hole_px"]
        self.amin, self.amax = np.pi / 4 * dmin ** 2, np.pi / 4 * dmax ** 2
        e = 2 * self.c["envelope_px"] + 1
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (e, e))
        self.win = cv2.createHanningWindow((2 * VERIFY_HALF + 1,) * 2, cv2.CV_32F)
        self.gx, self.gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.tile_win = cv2.createHanningWindow((BEND_TILE, BEND_TILE), cv2.CV_32F)
        self.orb = cv2.ORB_create(self.c["orb_features"])
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        feat = self._feat(master, box)
        if feat is None:
            raise ValueError("setup image has too little texture inside the box")
        self.master_feat = (cv2.perspectiveTransform(feat[0][:, None], self.M)[:, 0], feat[1])  # in view pixels
        self.region = cv2.warpPerspective(box, self.M, (w, h), flags=cv2.INTER_NEAREST)  # the box, in the view
        self.n_master = self._norm(cv2.warpPerspective(master, self.M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        self.reset()

    # ---------------------------------------------------------------- control
    def reset(self):
        """Forget every hit and re-learn the target: detection starts from the beginning."""
        self.hits = []
        self.hit_mask = np.zeros(self.size[::-1], np.uint8)
        self.counts, self.steps = {}, {}  # frames per status; what each step saw in the latest frame
        self.thr = None
        self._relearn()

    def _relearn(self, keep=False):
        """Re-capture the reference; hits stay. keep: remember the old reference, so that holes made while
        the target could not be judged are still counted once the new one is learned (see _recover)."""
        self.prev = (self.n_ref, self.ref_lo, self.ref_hi, self.thr) if keep and self.thr is not None else None
        self.ref, self.ref_feat, self.learn, self.tracks = None, None, [], []
        self.view, self.status, self.lost, self.busy = None, "LEARNING", 0, 0

    # ---------------------------------------------------------------- per frame
    def process(self, frame):
        """Feed one camera frame; returns the list of hits confirmed by this frame.
        What each step saw is left in self.steps (the console's Detection view draws it)."""
        self._steps = {"rejected": []}
        new = self._process(frame)
        self._steps["status"] = self.status
        self.counts[self.status] = self.counts.get(self.status, 0) + 1
        self.steps = self._steps  # one assignment, so a reader never sees a half-filled frame
        return new

    def _process(self, frame):
        st = self._steps
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        st["frame"] = g
        feat = self._feat(g, self.look if g.shape == self.look.shape else None)
        if self.ref is None:
            return self._learn(g, feat)
        H = self._align(feat, self.ref_feat)
        st["H"] = H
        if H is None:
            self.lost += 1
            self.status = "NO TARGET" if self.lost > 10 else "UNSTABLE"
            return []
        self.lost = 0
        cur, valid = self._warp(g, H)
        self.view = st["view"] = cur
        n = self._norm(cur)
        f = self._bend(n)
        if f is None:
            self.status = "UNSTABLE"
            return []
        n = cv2.remap(n, self.gx + f[..., 0], self.gy + f[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        st["norm"], st["bend_px"] = n, float(np.abs(f).max())
        if self._sharp(n, valid) < self.c["blur_ratio"] * self.ref_sharp:
            self.status = "BLUR"
            return []

        d = np.abs(n - self.n_ref)[::3, ::3][valid[::3, ::3] > 0]
        if d.size == 0:
            self.status = "UNSTABLE"
            return []
        thr = self.thr = max(self.c["min_contrast"], self.c["z_thresh"] * 1.4826 * float(np.median(d)))
        ch = self._change(n, self.ref_lo, self.ref_hi)
        st["change"], st["thr"] = ch, thr
        mask = (ch > thr) & (valid > 0) & (self.hit_mask == 0)
        if mask.sum() > self.c["max_changed"] * (valid > 0).sum():
            self.busy += 1
            self.status = "OCCLUDED"
            if self.busy > self.c["relearn_frames"]:
                self._relearn(keep=True)
            return []
        self.busy = 0

        blobs = self._blobs(mask.astype(np.uint8), n, thr)
        if blobs is None:
            self.status = "UNSTABLE"
            return []
        new = self._track(blobs, n, thr)
        st["tracks"] = [dict(t) for t in self.tracks]
        self.since_refresh += 1
        if not blobs and not self.tracks and self.since_refresh > self.c["refresh_frames"]:
            self._refresh(g, feat, n, valid)
        self.status = "LIVE"
        return new

    # ---------------------------------------------------------------- steps
    def _learn(self, g, feat):
        H = self._align(feat, self.master_feat)
        self._steps["H"] = H
        if H is None:
            self.status = "NO TARGET"
            return []
        self.status = "LEARNING"
        w, valid = self._warp(g, H)
        self.view = self._steps["view"] = w
        self.learn.append((self._sharp(self._norm(w), valid), g, feat, H))
        if len(self.learn) < self.c["ref_frames"]:
            return []
        best = max(s for s, *_ in self.learn)
        good = [x for x in self.learn if x[0] >= 0.7 * best]
        self.learn = []
        if len(good) < 3:  # still shaking: collect again
            return []
        # Line the frames up with the sharpest of them, not each with the setup picture: under other light
        # those matches are loose by pixels, and a median of frames that disagree smears edges into false holes.
        _, ga, fa, Ha = max(good, key=lambda x: x[0])
        stack = []
        for _, gi, fi, _ in good:
            Hi = np.eye(3) if gi is ga else self._align(fi, fa)
            if Hi is not None:
                stack.append(self._warp(gi, Ha @ Hi)[0])
        if len(stack) >= 3:
            self._set_ref(np.median(np.stack(stack), axis=0).astype(np.uint8), fa, Ha)
        return self._recover() if self.prev and self.ref is not None else []

    def _recover(self):
        """Holes made while the target could not be judged (the frames that forced the re-learn) are in the new
        reference and not in the old one. Count those that are a small change on an unchanged surround: what
        forced the re-learn (a lasting shadow, a smear) changes a wide area around its fragments."""
        old, lo, hi, thr = self.prev
        self.prev = None
        ch = self._change(self.n_ref, lo, hi)
        loose, h = ch > thr / 2, VERIFY_HALF
        m = (ch > thr) & (self.hit_mask == 0) & (self.region > 0)
        m[:h], m[-h:], m[:, :h], m[:, -h:] = False, False, False, False  # the surround must fit
        gy, gx = np.mgrid[-h:h + 1, -h:h + 1]
        found = []
        for x, y, r in self._blobs(m.astype(np.uint8), self.n_ref, thr, ref=old):
            xi, yi = int(round(x)), int(round(y))
            ring = np.hypot(gx + xi - x, gy + yi - y) > 2 * r + 3
            if loose[yi - h:yi + h + 1, xi - h:xi + h + 1][ring].mean() < 0.01:  # measured: holes <0.3%, shadow edge >3%
                found.append(self._confirm(self.n_ref, dict(x=x, y=y, r=r), thr, lo, hi))
        return found

    def _set_ref(self, ref, feat, H):
        """ref: the new reference, in view pixels. feat: features of the camera frame it was taken from, which
        H maps into the view. Frames are matched on camera-frame features: the straightened picture of an
        oblique camera is stretched, and its features would not match the camera's own."""
        p = cv2.perspectiveTransform(feat[0][:, None], H)[:, 0]
        xi, yi = np.round(p).astype(int).T
        w, h = self.size
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        ok[ok] = self.region[yi[ok], xi[ok]] > 0
        if ok.sum() < self.c["min_inliers"]:
            return
        self.ref, self.ref_feat = ref, (p[ok], feat[1][ok])
        self.n_ref = self._norm(ref)
        self.ref_lo = cv2.erode(self.n_ref, self.kernel)
        self.ref_hi = cv2.dilate(self.n_ref, self.kernel)
        self.ref_sharp = self._sharp(self.n_ref, None)
        self.since_refresh = 0
        # how the sheet hung while this reference was learned; hits are reported where they are on the print
        b = self._bend(self.n_ref, self.n_master)
        self.ref_bend = np.zeros(self.n_ref.shape + (2,), np.float32) if b is None else b

    def _refresh(self, g, feat, n, valid):
        # Re-anchor to the setup image, not the old reference, so alignment error never accumulates.
        if self._sharp(n, valid) < 0.8 * self.ref_sharp:
            return
        H = self._align(feat, self.master_feat)
        if H is not None:
            self._set_ref(self._warp(g, H)[0], feat, H)

    def _bend(self, n, ref=None):
        """Non-rigid stage: a flex sheet bends, which no homography models. Phase-correlate 64 px
        tiles against the reference (a hole is ~1% of a tile, so it cannot pull the estimate),
        drop textureless tiles, median-filter and interpolate into a smooth shift field."""
        T = BEND_TILE
        rows, cols = n.shape[0] // T, n.shape[1] // T
        sh = np.full((rows, cols, 2), np.nan, np.float32)
        for i in range(rows):
            for j in range(cols):
                a = (self.n_ref if ref is None else ref)[i * T:(i + 1) * T, j * T:(j + 1) * T]
                b = n[i * T:(i + 1) * T, j * T:(j + 1) * T]
                (dx, dy), resp = cv2.phaseCorrelate(a, b, self.tile_win)
                if resp > 0.15 and max(abs(dx), abs(dy)) < T / 4:
                    sh[i, j] = dx, dy
        ok = ~np.isnan(sh[..., 0])
        if ok.sum() < max(3, ok.size // 4):
            return np.zeros(n.shape + (2,), np.float32)  # too little texture: trust the homography
        sh[~ok] = np.median(sh[ok], axis=0)
        if rows >= 3 and cols >= 3:
            sh = np.dstack([cv2.medianBlur(np.ascontiguousarray(sh[..., k]), 3) for k in (0, 1)])
        if np.abs(sh).max() > 8:
            return None
        return cv2.resize(sh, n.shape[::-1], interpolation=cv2.INTER_LINEAR)

    def _blobs(self, mask, n, thr, ref=None):
        cnt, _, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if cnt > 200:
            return None
        out = []
        for i in range(1, cnt):
            _, _, w, h, a = st[i]
            cx, cy = cen[i]
            r = float(np.sqrt(a / np.pi))
            why = "size" if not self.amin <= a <= self.amax else \
                "shape" if max(w, h) > 2.5 * min(w, h) or a < 0.35 * w * h else \
                "moved" if self._shift_explains(n, cx, cy, r, thr, ref) else None
            if why:
                if a >= 4:  # specks of noise are not worth showing
                    self._steps["rejected"].append((float(cx), float(cy), r, why))
            else:
                out.append((float(cx), float(cy), r))
        return None if len(out) > 20 else out

    def _shift_explains(self, n, cx, cy, r, thr, ref=None):
        """True if re-aligning a local patch (flex bending, residual sway) makes the blob vanish."""
        h = VERIFY_HALF
        x0, y0 = int(round(cx)) - h, int(round(cy)) - h
        W, Hh = self.size
        if x0 < 0 or y0 < 0 or x0 + 2 * h + 1 > W or y0 + 2 * h + 1 > Hh:
            return False
        a = (self.n_ref if ref is None else ref)[y0:y0 + 2 * h + 1, x0:x0 + 2 * h + 1]
        b = n[y0:y0 + 2 * h + 1, x0:x0 + 2 * h + 1]
        (dx, dy), resp = cv2.phaseCorrelate(a, b, self.win)
        if resp < 0.1 or max(abs(dx), abs(dy)) > h / 2:
            return False  # no texture to re-align on: nothing to explain
        a = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1],
                           borderMode=cv2.BORDER_REPLICATE)
        k = np.ones((3, 3), np.uint8)
        rr = int(r) + 2
        core = self._change(b, cv2.erode(a, k), cv2.dilate(a, k))[h - rr:h + rr + 1, h - rr:h + rr + 1]
        return (core > thr).sum() < self.amin / 2

    def _outline(self, n, t, thr, lo, hi):
        """A confirmed hole's centre, radius and footprint. The centre is always the track's average: on the
        test holes it was closer than SAM's (worst 1.4 px against 3.0 px). Radius and outline come from SAM 2.1
        when it gives a plausible one, else from the change blob."""
        h, w = n.shape
        s = int(max(32, 4 * t["r"]))
        x0, y0 = max(0, int(t["x"]) - s), max(0, int(t["y"]) - s)
        x1, y1 = min(w, int(t["x"]) + s), min(h, int(t["y"]) + s)
        # the misalignment-tolerant change map, not the raw difference: raw differences keep faint
        # edges of the print (ring lines) that SAM merges with the hole
        d = self._change(n[y0:y1, x0:x1], lo[y0:y1, x0:x1], hi[y0:y1, x0:x1])
        cx, cy = t["x"] - x0, t["y"] - y0
        _, lab = cv2.connectedComponents((d > thr / 2).astype(np.uint8))
        c = lab[int(round(cy)), int(round(cx))]
        blob = (lab == c) if c else (d > thr / 2)
        gx, gy = np.meshgrid(np.arange(x1 - x0) - cx, np.arange(y1 - y0) - cy)
        near = np.hypot(gx, gy) <= 2 * t["r"] + 3
        m = self.outliner.outline(d / thr, cx, cy, t["r"], blob) if self.outliner else None
        if m is None or not self.amin / 2 <= m.sum() <= 2 * self.amax:
            return t["x"], t["y"], t["r"], "change", None, (x0, y0, blob & near)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) + (x0, y0)
        return (t["x"], t["y"], float(np.sqrt(m.sum() / np.pi)), "sam", edge,
                (x0, y0, ((m > 0) | blob) & near))

    def _track(self, blobs, n, thr):
        R2 = self.c["track_px"] ** 2
        for t in self.tracks:
            t["seen"] = False
        for cx, cy, r in blobs:
            near = [t for t in self.tracks if not t["seen"] and (t["x"] - cx) ** 2 + (t["y"] - cy) ** 2 <= R2]
            if near:
                t = near[0]
                k = t["n"]
                t.update(x=(t["x"] * k + cx) / (k + 1), y=(t["y"] * k + cy) / (k + 1),
                         r=max(t["r"], r), n=k + 1, miss=0, seen=True)
            else:
                self.tracks.append(dict(x=cx, y=cy, r=r, n=1, miss=0, seen=True))
        new, keep = [], []
        for t in self.tracks:
            t["miss"] += not t["seen"]
            if t["n"] >= self.c["confirm_frames"]:
                new.append(self._confirm(n, t, thr, self.ref_lo, self.ref_hi))
            elif t["miss"] <= self.c["max_missed"]:
                keep.append(t)
        self.tracks = keep
        return new

    def _confirm(self, n, t, thr, lo, hi):
        """Make a track a hit. Its hole joins the reference, so a later shot that widens it shows as new
        change; changes inside the hole itself (torn flaps moving) are ignored from now on."""
        x, y, r, how, edge, (x0, y0, foot) = self._outline(n, t, thr, lo, hi)
        ox, oy = self.origin
        px, py = int(round(x)) - 20, int(round(y)) - 20  # 40 px picture of the hole, for the operator
        patch = (self.view[max(0, py):py + 40, max(0, px):px + 40].copy(), max(0, px) + ox, max(0, py) + oy)
        b = self.ref_bend[min(int(y), self.size[1] - 1), min(int(x), self.size[0] - 1)]
        hit = dict(id=len(self.hits) + 1, x=x - b[0] + ox, y=y - b[1] + oy, r=r, outline=how,
                   edge=None if edge is None else edge - b + self.origin, patch=patch)
        self.hits.append(hit)
        foot = cv2.dilate(foot.astype(np.uint8), self.kernel) > 0
        win = (slice(y0, y0 + foot.shape[0]), slice(x0, x0 + foot.shape[1]))
        self.hit_mask[win][foot] = 255
        self.n_ref[win][foot] = n[win][foot]
        self.ref_lo, self.ref_hi = cv2.erode(self.n_ref, self.kernel), cv2.dilate(self.n_ref, self.kernel)
        return hit

    # ---------------------------------------------------------------- helpers
    def _feat(self, g, mask=None):
        kp, des = self.orb.detectAndCompute(g, mask)
        if des is None or len(kp) < 8:
            return None
        return np.float32([k.pt for k in kp]), des

    def _align(self, cur, tgt):
        """Homography taking current-frame pixels to box pixels, or None if not trustworthy."""
        if cur is None or tgt is None:
            return None
        good = [p[0] for p in self.bf.knnMatch(cur[1], tgt[1], k=2)
                if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < self.c["min_inliers"]:
            return None
        src = cur[0][[m.queryIdx for m in good]]
        dst = tgt[0][[m.trainIdx for m in good]]
        # MAGSAC fits tighter than plain RANSAC: far from the matched print (plain corners) that is pixels,
        # and pixels there turn an old hole's edge into a false new one
        H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, self.c["ransac_px"])
        if H is None or inl.sum() < self.c["min_inliers"] or inl.sum() < 0.2 * len(good):
            return None
        if hasattr(self, "_steps"):
            self._steps["matched"] = src[inl.ravel() > 0]
        w, h = self.size
        quad = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), np.linalg.inv(H))
        ratio = cv2.contourArea(quad) / float(w * h)
        return H if 0.5 < ratio < 2.0 and cv2.isContourConvex(quad) else None

    def _warp(self, g, H):
        cur = cv2.warpPerspective(g, H, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpPerspective(np.full(g.shape, 255, np.uint8), H, self.size, flags=cv2.INTER_NEAREST)
        return cur, cv2.erode(valid & self.region, self.kernel, iterations=2)

    def _norm(self, g):
        g = g.astype(np.float32) + 1.0
        return g / cv2.GaussianBlur(g, (0, 0), self.c["illum_sigma_px"])

    def _change(self, n, lo, hi):
        pol = self.c["polarity"]
        if pol == "dark":
            return lo - n
        if pol == "bright":
            return n - hi
        return np.maximum(lo - n, n - hi)

    @staticmethod
    def _sharp(n, valid):
        # pre-smoothing keeps sensor noise from passing for detail, so motion blur is still seen
        lap = cv2.Laplacian(cv2.GaussianBlur(n, (0, 0), 1.5), cv2.CV_32F)
        sel = lap if valid is None else lap[valid > 0]
        return float(sel.var()) if sel.size else 0.0


def snap_rings(H, g, radii, centre):
    """Refine a click calibration (camera px -> cm) on the printed ring lines. Seen at a slant, the ends of a
    ring's ellipse are not the ring's top / right / bottom / left: with a camera looking up from the target's
    base that puts the inner rings ~2 cm out. One ring and its centre fix the perspective, so the outer ring
    is fitted first (its ends are only mm out), then every ring. Returns (H, fit in mm), or (H, None) if the
    rings could not be found."""
    g = g.astype(np.float32)
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rings, fit = sorted(radii), None
    for use, half, w_centre in (([max(radii)], 1.2, 1.0), (rings, 0.8, 0.05), (rings, 0.4, 0.05)):
        Hinv, pts, rad = np.linalg.inv(H), [], []
        for r in use:
            s = r + np.linspace(-half, half, 49)  # a radial cut across where the line should be
            cm = np.stack([np.outer(np.cos(ang), s), np.outer(np.sin(ang), s)], -1).astype(np.float32)
            px = cv2.perspectiveTransform(cm.reshape(-1, 1, 2), Hinv).reshape(cm.shape)
            prof = cv2.remap(g, px[..., 0], px[..., 1], cv2.INTER_LINEAR, borderValue=-1)
            j = prof.argmax(1)
            i = np.arange(len(ang))
            ok = (j > 0) & (j < len(s) - 1) & (prof.min(1) >= 0) & (prof.max(1) - np.median(prof, 1) > 20)
            i, j = i[ok], j[ok]
            a, b, c = prof[i, j - 1], prof[i, j], prof[i, j + 1]  # the line's peak, to a fraction of a sample
            peak = s[j] + np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -0.5, 0.5) * (s[1] - s[0])
            on = np.c_[peak * np.cos(ang[i]), peak * np.sin(ang[i])].astype(np.float32)
            pts.append(cv2.perspectiveTransform(on.reshape(-1, 1, 2), Hinv).reshape(-1, 2))
            rad.append(np.full(len(on), r))
        pts, rad = np.concatenate(pts), np.concatenate(rad)
        if len(pts) < 40:
            return H, fit
        for _ in range(2):  # fit, then again without the outliers (bullet holes, ring labels, glare)
            H, e = _fit_circles(H, pts, rad, centre, w_centre)
            keep = np.abs(e) <= max(0.3, 3 * 1.4826 * np.median(np.abs(e)))
            pts, rad = pts[keep], rad[keep]
        fit = 10 * float(np.sqrt(np.mean(e[keep] ** 2)))
    return H, fit


def _fit_circles(H, pts, rad, centre, w_centre):
    """Levenberg-Marquardt on the homography: each point lands on its ring, and the clicked centre near 0,0."""
    m, sd = pts.mean(0), pts.std()
    T = np.array([[1 / sd, 0, -m[0] / sd], [0, 1 / sd, -m[1] / sd], [0, 0, 1]])  # well-scaled pixels
    G = H @ np.linalg.inv(T)
    q = np.c_[(pts - m) / sd, np.ones(len(pts))]
    qc = np.r_[(np.float64(centre) - m) / sd, 1]

    def err(v):
        M = np.append(v, 1).reshape(3, 3)
        u = q @ M.T
        c = M @ qc
        return np.r_[np.hypot(u[:, 0] / u[:, 2], u[:, 1] / u[:, 2]) - rad, w_centre * c[:2] / c[2]]

    v, lam = (G / G[2, 2]).ravel()[:8], 1e-3
    e = err(v)
    for _ in range(60):
        J = np.stack([(err(v + d) - e) / 1e-7 for d in np.eye(8) * 1e-7], 1)
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(8), -J.T @ e)
        e2 = err(v + step)
        if e2 @ e2 < e @ e:
            v, e, lam = v + step, e2, lam / 3
            if np.abs(step).max() < 1e-10:
                break
        else:
            lam *= 5
    return np.append(v, 1).reshape(3, 3) @ T, e[:len(pts)]


class Calib:
    """Maps pixels to centimetres on the target (ring centre = 0,0, head straight up) and scores hits."""

    def __init__(self, points, target, figure=None, image=None):
        self.rings = sorted(target["rings_cm"])  # [[diameter_cm, score], ...]
        self.outside = target.get("outside_score", 0)
        self.figure_score = target.get("figure_score", self.outside)  # on the figure, outside the rings
        self.head = target.get("head")          # {"radius_cm": .., "score": ..} or None
        # figure outline traced at setup, in setup-image pixels; None = only rings and head score
        self.figure = np.float32(figure).reshape(-1, 1, 2) if figure and len(figure) >= 3 else None
        R = self.rings[-1][0] / 2
        cm = np.float32([[0, 0], [0, -R], [R, 0], [0, R], [-R, 0]])
        H, _ = cv2.findHomography(np.float32(points[:5]), cm, 0)
        self.fit_mm = None  # how well the printed rings fit, when calibrated from the picture
        if image is not None:
            H, self.fit_mm = snap_rings(H, image, [d / 2 for d, _ in self.rings], points[0])
        # turn so the head (else the clicked top of the ring) is straight up: a camera may hang upside down
        x, y = cv2.perspectiveTransform(np.float32([[points[5] if len(points) > 5 else points[1]]]), H)[0, 0]
        a = -np.pi / 2 - np.arctan2(y, x)
        self._set(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ H)
        self.head_cm = self.cm(*points[5]) if len(points) > 5 else None

    def _set(self, H):
        self.H, self.Hinv = H, np.linalg.inv(H)
        a, b = cv2.perspectiveTransform(np.float32([[[0, 0], [1, 0]]]), self.Hinv)[0]
        self.px_per_cm = float(np.hypot(*(b - a)))

    def moved(self, M):
        """The same calibration for pictures transformed by M (3x3, old pixels -> new pixels)."""
        c = copy.copy(self)
        c._set(self.H @ np.linalg.inv(M))
        if self.figure is not None:
            c.figure = cv2.perspectiveTransform(self.figure, M)
        return c

    def cm(self, x, y):
        return cv2.perspectiveTransform(np.float32([[[x, y]]]), self.H)[0, 0]

    def px(self, pts_cm):
        return cv2.perspectiveTransform(np.float32([pts_cm]), self.Hinv)[0]

    def score(self, hit):
        """A hole touching a ring line takes the higher score."""
        p = self.cm(hit["x"], hit["y"])
        r_cm = hit["r"] / self.px_per_cm
        if self.head and self.head_cm is not None and \
                np.hypot(*(p - self.head_cm)) - r_cm <= self.head["radius_cm"]:
            return self.head["score"], "HEAD"
        d = np.hypot(*p) - r_cm
        for diam, s in self.rings:
            if d <= diam / 2:
                return s, f"{diam:g}cm"
        if self.figure is not None and \
                cv2.pointPolygonTest(self.figure, (float(hit["x"]), float(hit["y"])), True) >= -hit["r"]:
            return self.figure_score, "FIGURE"
        return self.outside, "OUT"

    def group_cm(self, hits):
        p = [self.cm(h["x"], h["y"]) for h in hits]
        return max((np.hypot(*(a - b)) for i, a in enumerate(p) for b in p[i + 1:]), default=0.0)


def straighten(c, g, target, dcfg, outliner=None):
    """A lane's calibration and detector, both working on the camera picture straightened square-on to the
    sheet: an oblique camera (say at the target's base, looking up) sees far holes smaller and squashed.
    c is the lane's setup (box, clicks, figure) on its setup picture g. Returns (calib, detector, still);
    the detector takes camera frames as they come, and still is the straightened setup picture."""
    cam = Calib(c["points"], target, c.get("figure"), g)
    x, y, w, h = c["roi"]
    q = cv2.perspectiveTransform(np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]), cam.H)[0]
    (x0, y0), (x1, y1) = q.min(0), q.max(0)  # the box as it lies on the sheet, in cm
    o, ex, ey = cv2.perspectiveTransform(np.float32([[[0, 0], [1, 0], [0, 1]]]), cam.Hinv)[0]
    k = float(np.sqrt(abs(np.cross(ex - o, ey - o))))  # the camera's own px per cm at the ring centre
    k = min(k, float(np.sqrt(dcfg["view_max_px"] / ((x1 - x0) * (y1 - y0)))))
    M = np.array([[k, 0, -k * x0], [0, k, -k * y0], [0, 0, 1]]) @ cam.H
    size = (int((x1 - x0) * k), int((y1 - y0) * k))
    det = HitDetector(g, c["roi"], dcfg, [d / 10 * k for d in dcfg["hole_mm"]], outliner, view=(M, size))
    return cam.moved(M), det, cv2.warpPerspective(g, M, size)


class Source:
    """Camera index, RTSP/HTTP URL or video file. Live sources always hand out the newest frame."""

    def __init__(self, src):
        self.src = src
        self.live = isinstance(src, int) or "://" in str(src)
        self.frame, self.ended = None, False
        self.lock = threading.Lock()
        if self.live:
            threading.Thread(target=self._pump, daemon=True).start()
        else:
            self.cap = cv2.VideoCapture(str(src))

    def _pump(self):
        while True:
            cap = cv2.VideoCapture(self.src)
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame = f
            cap.release()
            time.sleep(1.0)  # camera or Wi-Fi link dropped: reconnect

    def read(self):
        """Next unseen frame, or None (never the same frame twice: persistence counts frames)."""
        if not self.live:
            ok, f = self.cap.read()
            self.ended = not ok
            return f if ok else None
        with self.lock:
            f, self.frame = self.frame, None
        return f


LOG_LOCK = threading.Lock()


class Lane:
    def __init__(self, lcfg, target, dcfg, base, outliner=None):
        self.name, self.target_name = lcfg["name"], lcfg.get("target", "Fig11")
        self.target, self.dcfg, self.outliner = target, dcfg, outliner
        self.trainee = ""  # trainee ID logged with each hit
        slug = "".join(ch if ch.isalnum() else "_" for ch in self.name)
        self.cfile, self.mfile = base / "calib" / f"{slug}.json", base / "calib" / f"{slug}.png"
        self.log = base / "hits.csv"
        src = lcfg.get("source")  # null: no camera on this lane yet
        self.src = None if src is None else Source(src if isinstance(src, int) or "://" in src else str(base / src))
        self.det = self.cal = None
        self.raw, self.raw_t, self.cmd, self.session = None, 0.0, None, 1
        self.paused = True  # detection waits for Start
        self.snap = (None, [], "SETUP")
        self.load()
        if self.src is None:
            self.snap = (None, [], "NO CAMERA")
        else:
            threading.Thread(target=self._work, daemon=True).start()

    def load(self):
        self.det = self.cal = None
        if not self.cfile.exists():
            self.snap = (None, [], "NOT SET UP")
            return
        c = json.loads(self.cfile.read_text())
        self.cal, self.det, self.still = straighten(c, cv2.imread(str(self.mfile), cv2.IMREAD_GRAYSCALE),
                                                    self.target, self.dcfg, self.outliner)
        self.snap = (None, [], "LEARNING")

    def set_target(self, name, target):
        """New region scores (or sheet type) for this lane: its hits are re-scored, not lost."""
        self.target_name, self.target = name, target
        if self.cfile.exists():
            c = json.loads(self.cfile.read_text())
            g = cv2.imread(str(self.mfile), cv2.IMREAD_GRAYSCALE)
            self.cal = Calib(c["points"], target, c.get("figure"), g).moved(self.det.M)

    def reset(self):
        self.cmd = "reset"  # applied by the worker thread between frames, running or stopped

    def _work(self):
        while True:
            det = self.det
            if self.cmd == "reset" and det is not None:
                self.cmd = None
                det.reset()
                self.session += 1
                self.snap = (None, [], "LEARNING")
                if not self.src.live:  # a test video starts over too
                    self.src.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.src.ended = False
            idle = self.paused or det is None
            # a video file holds its place while idle (once it has a picture); a camera keeps its picture fresh
            if idle and self.raw is not None and not self.src.live:
                time.sleep(0.05)
                continue
            f = self.src.read()
            if f is None:
                time.sleep(0.005)
                if self.src.ended:
                    self.snap = (*self.snap[:2], "END OF VIDEO")
                    time.sleep(0.2)
                continue
            s = self.dcfg["process_width"] / f.shape[1]
            if s < 1:
                f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            self.raw, self.raw_t = f, time.time()
            if idle:
                continue
            for h in det.process(f):
                self._log(h)
            self.snap = (det.view, list(det.hits), det.status)

    def _log(self, h):
        x, y = self.cal.cm(h["x"], h["y"])
        score, region = self.cal.score(h)
        dia_mm = 20 * h["r"] / self.cal.px_per_cm
        print(f"{self.name}: hit {h['id']} {region} score {score}  ({x:+.1f}, {-y:+.1f}) cm  "
              f"hole {dia_mm:.0f} mm ({h['outline']})", flush=True)
        with LOG_LOCK:
            new = not self.log.exists()
            with self.log.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "lane", "session", "trainee", "hit", "x_cm", "y_cm", "region", "score",
                                "diameter_mm", "outline"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), self.name, self.session, self.trainee,
                            h["id"], f"{x:.1f}", f"{-y:.1f}", region, score, f"{dia_mm:.1f}", h["outline"]])


if __name__ == "__main__":  # the operator console lives in master_control.py
    import master_control
    master_control.main(sys.argv[1] if len(sys.argv) > 1 else "lanes.json")
