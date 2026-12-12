#!/usr/bin/env python3
"""Master Control System: the range operator's console, laid out like the client's video.

    python master_control.py lanes.json

Across the top: Configure, Mode, Current Session Print, After Action Review, Exit. Below: Setup /
Start / Stop and the Hit Indicators key, then one card per lane: the target with every hit marked,
status lights, Hits / Fired, Change TGT, the firer's details and Score / Classification / Possible
Score. Click a target picture to see it large: the scored sheet (Target view), what the camera sees
(Camera view), or each detection step live (Detection view). Click "LaneId" to put a firer on the lane.
Mode > Reset clears every lane so detection starts again from the beginning.
Trainees and the Configure lists live in range.db (SQLite) beside lanes.json; every hit is also
written to hits.csv. Detection itself is target_hits.py.
"""
import csv
import functools
import getpass
import html
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from target_hits import DEFAULTS, HoleOutliner, Lane

# colours read off the client's screen
NAVY, WIN, CARD, EDGE = "#2c4469", "#e3e9f0", "#b3c7de", "#8ea5c2"
INFO, SCORE, LINK, RED = "#adc3dd", "#c4e4e8", "#2a63d4", "#ff5a3c"
FIELD, KEYBOX, TEXT = "#e8e8e8", "#d3d7dc", "#1d2733"
MARK = {"hit": (40, 185, 70), "miss": (0, 150, 175), "cross": (225, 35, 35), "down": (28, 46, 110),
        "extra": (230, 40, 40)}
STATE = {"LIVE": "Live", "LEARNING": "Learning", "BLUR": "Blurred", "UNSTABLE": "Moving",
         "OCCLUDED": "Covered", "NO TARGET": "Target down", "END OF VIDEO": "Video ended"}
LISTS = (("Company", "company", "C"), ("Batch", "batch", "B"), ("Firing Position", "position", "F"),
         ("Weapon Details", "weapon", "W"), ("Rank Details", "rank", "R"))
PRACTICES = ["Custom", "Grouping", "Application"]
FONT_FILES = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


@functools.lru_cache(maxsize=None)
def F(size, bold=False, underline=False):
    """Segoe UI as on the client's screen; Tk points look smaller on a Mac, so they are scaled up there."""
    fam = next((f for f in ("Segoe UI", "Tahoma", "Arial") if f in tkfont.families()), "TkDefaultFont")
    style = " ".join(s for s, on in (("bold", bold), ("underline", underline)) if on) or "normal"
    return fam, round(size * (1.3 if sys.platform == "darwin" else 1)), style


@functools.lru_cache(maxsize=None)
def pil_font(size):
    for f in FONT_FILES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


# ------------------------------------------------------------------ drawing
def marker(d, x, y, kind, s):
    """The Hit Indicators symbols: hit, miss, cross fire, target down, extra."""
    c = MARK[kind]
    if kind == "hit":
        d.ellipse([x - s, y - s, x + s, y + s], fill=c, outline=(15, 55, 25), width=max(1, s // 3))
    elif kind == "cross":
        for a, b in (((x - s, y - s), (x + s, y + s)), ((x + s, y - s), (x - s, y + s))):
            d.line([a, b], fill=c, width=max(2, s // 2))
    else:
        k = -1 if kind == "down" else 1
        d.polygon([(x, y - k * s), (x + s, y + k * s * 0.8), (x - s, y + k * s * 0.8)], fill=c, outline=(0, 0, 0))


def photo(im, n=None):
    """PIL -> Tk; icons are drawn 4x and shrunk to n for smooth edges."""
    return ImageTk.PhotoImage(im if n is None else im.resize((n, n), Image.LANCZOS))


def key_icon(kind, n=14):
    im = Image.new("RGBA", (4 * n, 4 * n))
    marker(ImageDraw.Draw(im), 2 * n, 2 * n, kind, int(1.6 * n))
    return photo(im, n)


def light(kind, n=18):
    """Status light: green tick, amber dot, or the video's red cross."""
    N = 4 * n
    im = Image.new("RGBA", (N, N))
    d = ImageDraw.Draw(im)
    d.ellipse([2, 2, N - 3, N - 3], fill={"ok": (40, 170, 70), "warn": (240, 165, 20), "bad": (222, 48, 82)}[kind],
              outline="white", width=5)
    w = N // 9
    if kind == "bad":
        d.line([(N * .33, N * .33), (N * .67, N * .67)], fill="white", width=w)
        d.line([(N * .67, N * .33), (N * .33, N * .67)], fill="white", width=w)
    elif kind == "ok":
        d.line([(N * .28, N * .52), (N * .44, N * .68), (N * .72, N * .34)], fill="white", width=w, joint="curve")
    else:
        d.ellipse([N * .38, N * .38, N * .62, N * .62], fill="white")
    return photo(im, n)


def tool_button(text, letter, kind, pressed=False, n=84):
    """The grey Setup / Start / Stop buttons, with their Alt-key letter in the corner."""
    N = 4 * n
    top, bot = ((150, 150, 150), (95, 95, 95)) if pressed else ((192, 192, 192), (118, 118, 118))
    grad = Image.new("RGB", (1, N))
    for y in range(N):
        grad.putpixel((0, y), tuple(int(top[i] + (bot[i] - top[i]) * y / N) for i in range(3)))
    im = Image.new("RGBA", (N, N))
    mask = Image.new("L", (N, N))
    ImageDraw.Draw(mask).rounded_rectangle([8, 8, N - 9, N - 9], 28, fill=255)
    im.paste(grad.resize((N, N)), (0, 0), mask)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8, 8, N - 9, N - 9], 28, outline=(85, 85, 85), width=6)
    cx, cy, ic = N // 2, int(N * 0.40), (238, 238, 238)
    if kind == "gear":
        rad = [80 if (k // 2) % 2 == 0 else 60 for k in range(32)]
        d.polygon([(cx + r * math.cos(k * math.pi / 16), cy + r * math.sin(k * math.pi / 16))
                   for k, r in enumerate(rad)], fill=ic, outline=(110, 110, 110), width=3)
        d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(150, 150, 150))
    elif kind == "play":
        d.polygon([(cx - 48, cy - 60), (cx + 64, cy), (cx - 48, cy + 60)], fill=ic)
    else:
        d.rectangle([cx - 50, cy - 50, cx + 50, cy + 50], fill=ic)
    d.text((cx, int(N * 0.82)), text, font=pil_font(64), fill="white", anchor="mm", stroke_width=2,
           stroke_fill=(80, 80, 80))
    d.text((30, 20), letter, font=pil_font(44), fill="white")
    return photo(im, n)


def picture(img, marks, w, h, labels=False, pad=True):
    """img fitted in w x h with marks = [(x, y, kind, points)] in img pixels; labels writes the points."""
    s = min(w / img.width, h / img.height)
    im = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    m = max(3, round(min(im.size) / (55 if labels else 40)))
    for x, y, kind, pts in marks:
        x, y = x * s, y * s
        marker(d, x, y, kind, m)
        if labels:
            d.text((x + m + 2, y - m), str(pts), font=pil_font(max(12, 2 * m + 4)), fill=MARK[kind], anchor="ls",
                   stroke_width=3, stroke_fill="white")
    if not pad:
        return im
    out = Image.new("RGB", (w, h), "white")
    out.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return out


STEP_STATE = {"LIVE": ("Frame judged", (40, 170, 70)), "LEARNING": ("Learning the target", (60, 130, 230)),
              "BLUR": ("Blurred: frame skipped", (240, 165, 20)), "UNSTABLE": ("Moving: frame skipped", (240, 165, 20)),
              "OCCLUDED": ("Covered: frame skipped", (240, 165, 20)), "NO TARGET": ("No target in view", (222, 48, 82))}


def _fit(a, w, h):
    """numpy gray/RGB or PIL image fitted in w x h; returns the image and its scale."""
    im = a if isinstance(a, Image.Image) else Image.fromarray(a).convert("RGB")
    k = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR), k


def detection_picture(det, w, h):
    """The detector's steps for its latest frame, as six labelled panels (the Detection view)."""
    st, c = det.steps, det.c
    out = Image.new("RGB", (w, h), (24, 38, 62))
    d = ImageDraw.Draw(out)
    f_big, f_small = pil_font(max(14, h // 40)), pil_font(max(12, h // 52))
    text, col = STEP_STATE.get(st.get("status"), ("Waiting for frames", (150, 160, 175)))
    d.rounded_rectangle([10, 8, 22 + d.textlength(text, font=f_big) + 26, 8 + h // 22], 6, fill=col)
    d.text((24, 8 + h // 44), text, font=f_big, fill="white", anchor="lm")
    n = det.counts
    tally = (f"frames judged {n.get('LIVE', 0)}   ·   skipped: blurred {n.get('BLUR', 0)}, moving "
             f"{n.get('UNSTABLE', 0)}, covered {n.get('OCCLUDED', 0)}   ·   learning {n.get('LEARNING', 0)}")
    d.text((w - 12, 8 + h // 44), tally, font=f_small, fill=(210, 220, 235), anchor="rm")
    top, pad, cap = 16 + h // 22, 10, max(18, h // 30)
    cw, chh = (w - 4 * pad) // 3, (h - top - 3 * pad) // 2
    view = st.get("view")
    view = det.view if view is None else view

    def frame_panel(pw, ph):
        g = st.get("frame")
        if g is None:
            return None, ""
        im, k = _fit(g, pw, ph)
        dd = ImageDraw.Draw(im)
        for x, y in (st.get("matched") if st.get("matched") is not None else [])[::5]:
            dd.ellipse([x * k - 1.5, y * k - 1.5, x * k + 1.5, y * k + 1.5], fill=(255, 210, 0))
        if st.get("H") is not None:
            bw, bh = det.size
            q = cv2.perspectiveTransform(np.float32([[[0, 0], [bw, 0], [bw, bh], [0, bh]]]), np.linalg.inv(st["H"]))
            dd.polygon([(x * k, y * k) for x, y in q[0]], outline=(60, 230, 90), width=3)
        m = st.get("matched")
        return im, f"{0 if m is None else len(m)} features matched to the setup picture"

    def view_panel(pw, ph):
        if view is None:
            return None, ""
        return _fit(view, pw, ph)[0], "warped straight-on: sway, tilt and zoom removed"

    def norm_panel(pw, ph):
        nn = st.get("norm")
        if nn is None:
            return None, ""
        lo, hi = np.percentile(nn[::4, ::4], (1, 99))
        g = np.clip((nn - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
        return _fit(g, pw, ph)[0], f"brightness / local average; sheet bend followed ({st['bend_px']:.1f} px)"

    def change_panel(pw, ph):
        ch = st.get("change")
        if ch is None:
            return None, ""
        # square root so the noise floor shows; dilated so a hole survives shrinking to the panel
        g = (np.sqrt(np.clip(ch / (1.5 * st["thr"]), 0, 1)) * 255).astype(np.uint8)
        g = cv2.dilate(g, np.ones((5, 5), np.uint8))
        heat = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        return _fit(heat, pw, ph)[0], f"threshold {st['thr']:.2f} = {c['z_thresh']:g} x this frame's noise"

    def cand_panel(pw, ph):
        if view is None or st.get("tracks") is None:
            return None, ""
        im, k = _fit(Image.fromarray(view).convert("RGB").point(lambda v: v * 0.7), pw, ph)
        dd = ImageDraw.Draw(im)
        for x, y, r, why in sorted(st["rejected"], key=lambda t: -t[2])[:25]:
            R = max(5, r * k + 3)
            dd.ellipse([x * k - R, y * k - R, x * k + R, y * k + R], outline=(255, 70, 60), width=2)
            right = x * k + R + 50 < im.width
            dd.text((x * k + (R + 2 if right else -R - 2), y * k), why, font=f_small, fill=(255, 110, 100),
                    anchor="lm" if right else "rm", stroke_width=2, stroke_fill="black")
        for t in st["tracks"]:
            R = max(6, t["r"] * k + 4)
            dd.ellipse([t["x"] * k - R, t["y"] * k - R, t["x"] * k + R, t["y"] * k + R], outline=(255, 215, 0), width=3)
            right = t["x"] * k + R + 40 < im.width
            dd.text((t["x"] * k + (R + 2 if right else -R - 2), t["y"] * k), f"{t['n']}/{c['confirm_frames']}",
                    font=f_small, fill=(255, 225, 60), anchor="lm" if right else "rm", stroke_width=2,
                    stroke_fill="black")
        return im, f"yellow: seen in n of {c['confirm_frames']} frames   red: rejected"

    def hits_panel(pw, ph):
        if view is None:
            return None, ""
        im, k = _fit(view, pw, ph)
        dd = ImageDraw.Draw(im)
        ox, oy = det.origin
        for hh in list(det.hits):
            R = max(7, hh["r"] * k + 5)
            dd.ellipse([(hh["x"] - ox) * k - R, (hh["y"] - oy) * k - R, (hh["x"] - ox) * k + R,
                        (hh["y"] - oy) * k + R], outline=(40, 235, 90), width=1)
            if hh.get("edge") is not None:
                dd.polygon([((x - ox) * k, (y - oy) * k) for x, y in hh["edge"]], outline=(40, 235, 90), width=2)
            else:
                R = hh["r"] * k
                dd.ellipse([(hh["x"] - ox) * k - R, (hh["y"] - oy) * k - R, (hh["x"] - ox) * k + R,
                            (hh["y"] - oy) * k + R], outline=(40, 235, 90), width=2)
            dd.text(((hh["x"] - ox) * k + 9, (hh["y"] - oy) * k - 9), str(hh["id"]), font=f_small,
                    fill=(60, 255, 110), anchor="ls", stroke_width=2, stroke_fill="black")
        return im, f"{len(det.hits)} confirmed; outlined by " + ("SAM 2.1" if det.outliner else "the change map")

    panels = (("1  Find the target", frame_panel), ("2  Lock onto it", view_panel),
              ("3  Divide out the lighting", norm_panel), ("4  Compare with the clean target", change_panel),
              ("5  Candidate holes", cand_panel), ("6  Confirmed hits", hits_panel))
    for idx, (title, fn) in enumerate(panels):
        x0, y0 = pad + (idx % 3) * (cw + pad), top + pad + (idx // 3) * (chh + pad)
        d.rectangle([x0, y0, x0 + cw, y0 + chh], fill=(14, 24, 40))
        d.text((x0 + 8, y0 + cap // 2 + 2), title, font=f_big, fill="white", anchor="lm")
        im, note = fn(cw - 8, chh - 2 * cap - 8)
        if im is None:
            msg = STEP_STATE.get(st.get("status"), ("waiting",))[0] if st else "waiting for frames"
            d.text((x0 + cw // 2, y0 + chh // 2), msg, font=f_small, fill=(150, 160, 175), anchor="mm")
            continue
        out.paste(im, (x0 + (cw - im.width) // 2, y0 + cap + 4 + (chh - 2 * cap - 8 - im.height) // 2))
        d.text((x0 + 8, y0 + chh - cap // 2 - 2), note, font=f_small, fill=(200, 210, 225), anchor="lm")
    return out


# ------------------------------------------------------------------ data
class DB:
    """Trainees and the Configure lists (company, batch, firing position, weapon, rank), in SQLite."""
    COLS = ("tid", "name", "rank", "company", "weapon", "batch", "position")

    def __init__(self, path):
        self.c = sqlite3.connect(path)
        self.c.executescript(
            "CREATE TABLE IF NOT EXISTS lists (kind TEXT, name TEXT, PRIMARY KEY (kind, name));"
            "CREATE TABLE IF NOT EXISTS trainee (tid TEXT PRIMARY KEY, name TEXT, rank TEXT, company TEXT,"
            " weapon TEXT, batch TEXT, position TEXT);")

    def run(self, sql, *args):
        with self.c:
            self.c.execute(sql, args)

    def items(self, kind):
        return [r[0] for r in self.c.execute("SELECT name FROM lists WHERE kind=? ORDER BY name", (kind,))]

    def trainees(self):
        return [dict(zip(self.COLS, r)) for r in
                self.c.execute(f"SELECT {','.join(self.COLS)} FROM trainee ORDER BY tid")]

    def save_trainee(self, t):
        self.run(f"INSERT OR REPLACE INTO trainee ({','.join(self.COLS)}) VALUES (?,?,?,?,?,?,?)",
                 *[t[k] for k in self.COLS])
        for k in ("company", "rank", "weapon", "batch", "position"):  # a new value joins its list
            if t[k]:
                self.run("INSERT OR IGNORE INTO lists VALUES (?,?)", k, t[k])


def blank_firer():
    return dict(tid="", name="", weapon="", practice="Custom", rounds=0, range="", timer=0)


# ------------------------------------------------------------------ main window
class App:
    def __init__(self, root, cfg_path, cfg, lanes):
        self.root, self.cfg_path, self.cfg, self.lanes = root, Path(cfg_path), cfg, lanes
        self.base = self.cfg_path.resolve().parent
        self.db = DB(self.base / "range.db")
        self.firer = [blank_firer() for _ in lanes]
        self.run = [{"state": "Stopped", "t_end": None} for _ in lanes]
        self.detail, self._stock = None, {}
        root.title(cfg.get("title", "Master Control System"))
        root.configure(bg=WIN)
        self._style()
        self.lights = {k: light(k) for k in ("ok", "warn", "bad")}
        self._menu_bar()
        self._toolbar()
        self.area = tk.Frame(root, bg=WIN)
        self.area.pack(fill="both", expand=True, padx=18, pady=(8, 30))
        cols = max(5, len(lanes))
        thumb = int((root.winfo_screenwidth() - 40) / cols * 0.52)
        self.cards = [Card(self, i, thumb) for i in range(len(lanes))]
        for i, c in enumerate(self.cards):
            c.grid(row=0, column=i, sticky="nsew", padx=8)
        for i in range(cols):
            self.area.columnconfigure(i, weight=1, uniform="lane")
        self.area.rowconfigure(0, weight=0)  # cards keep their own height, as in the video
        root.protocol("WM_DELETE_WINDOW", self.exit)
        self.tick()

    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure("TCombobox", fieldbackground=FIELD, background="#d6d6d6", foreground="#555")
        st.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", "#555")])
        st.configure("TButton", font=F(10), padding=(12, 3))
        st.configure("Treeview", font=F(10), rowheight=int(F(10)[1] * 2.1))
        st.configure("Treeview.Heading", font=F(10, True), background="#dfe6ee")
        for w in ("TRadiobutton", "TCheckbutton"):
            st.configure(f"Navy.{w}", background=NAVY, foreground="white", font=F(10, True))
            st.map(f"Navy.{w}", background=[("active", NAVY)])
        self.root.option_add("*TCombobox*Listbox.font", F(10))

    def _menu_bar(self):
        bar = tk.Frame(self.root, bg=NAVY)
        bar.pack(fill="x")

        def item(text, cmd=None, fg="white", side="left"):
            lab = tk.Label(bar, text=text, bg=NAVY, fg=fg, font=F(11, True), padx=11, pady=7,
                           cursor="hand2" if cmd else "")
            lab.pack(side=side)
            if cmd:
                lab.bind("<Button-1>", lambda e: cmd(lab))
            return lab

        def drop(menu):
            return lambda lab: menu.tk_popup(lab.winfo_rootx(), lab.winfo_rooty() + lab.winfo_height())

        conf = tk.Menu(self.root, tearoff=0)
        conf.add_command(label="Trainee", accelerator="T", command=lambda: TraineeDialog(self))
        for title, kind, acc in LISTS:
            conf.add_command(label=title, accelerator=acc, command=lambda t=title, k=kind: ListDialog(self, t, k))
        conf.add_command(label="Target - Region Scores", accelerator="S", command=lambda: RegionDialog(self))
        conf.add_separator()
        conf.add_command(label="Backup DB", accelerator="BU", command=self.backup)
        conf.add_command(label="Restore DB", accelerator="RD", command=self.restore)
        conf.add_command(label="Restart App", accelerator="RS", command=self.restart)
        item("Configure", drop(conf))
        mode = tk.Menu(self.root, tearoff=0)
        mode.add_command(label="Firer", command=lambda: self.set_mode("Firer"))
        mode.add_command(label="Reset", command=self.master_reset)
        self.mode = item("Mode : Firer", drop(mode), fg=RED)
        item("Current Session Print", lambda lab: self.print_session())
        item("After Action Review", lambda lab: ReviewDialog(self))
        item("Exit", lambda lab: self.exit(), fg=RED)
        item(self.cfg.get("version_label", "v1.0"))
        item(f"Login : {getpass.getuser()}")
        item(f"Dated : {datetime.now():%d-%m-%Y}", side="right")

    def _toolbar(self):
        tb = tk.Frame(self.root, bg=WIN)
        tb.pack(fill="x", padx=26, pady=(14, 4))
        self._imgs = []
        for text, letter, kind, cmd in (("Setup", "u", "gear", self.setup_menu), ("Start", "a", "play", self.start),
                                        ("Stop", "o", "stop", self.stop)):
            up, down = tool_button(text, letter, kind), tool_button(text, letter, kind, True)
            self._imgs += [up, down]
            b = tk.Label(tb, image=up, bg=WIN, bd=0, cursor="hand2")
            b.pack(side="left", padx=(0, 12), anchor="n")
            b.bind("<ButtonPress-1>", lambda e, b=b, d=down: b.configure(image=d))
            b.bind("<ButtonRelease-1>", lambda e, b=b, u=up, c=cmd: (b.configure(image=u), c(b)))
            self.root.bind(f"<Alt-{letter}>", lambda e, b=b, c=cmd: c(b))
        key = tk.Frame(tb, bg=KEYBOX, highlightthickness=1, highlightbackground="#aab2bc")
        key.pack(side="left", padx=(170, 0), anchor="n", pady=(10, 0))
        tk.Label(key, text="Hit Indicators", bg=KEYBOX, fg=TEXT, font=F(10, True)).grid(
            row=0, column=0, columnspan=6, sticky="w", padx=6, pady=(3, 0))
        for kind, text, r, c in (("hit", "Hit", 1, 0), ("miss", "Miss", 1, 2), ("cross", "Cross Fire", 1, 4),
                                 ("down", "Target Down", 2, 0), ("extra", "Extra", 2, 3)):
            self._imgs.append(key_icon(kind))
            tk.Label(key, image=self._imgs[-1], bg=KEYBOX).grid(row=r, column=c, padx=(8, 2), pady=3)
            tk.Label(key, text=text, bg=KEYBOX, fg=TEXT, font=F(10)).grid(
                row=r, column=c + 1, sticky="w", padx=(0, 6), columnspan=2 if kind == "down" else 1)

    # -------------------------------------------------------------- actions
    def setup_menu(self, b):
        m = tk.Menu(self.root, tearoff=0)
        for i, ln in enumerate(self.lanes):
            m.add_command(label=f"{ln.name}  ({ln.target_name})" if ln.src else f"{ln.name}  (no camera)",
                          state="normal" if ln.src else "disabled", command=lambda i=i: self.setup(i))
        m.tk_popup(b.winfo_rootx(), b.winfo_rooty() + b.winfo_height())

    def setup(self, i):
        if self.lanes[i].raw is None:
            messagebox.showerror("Setup", f"No picture from the {self.lanes[i].name} camera yet.", parent=self.root)
        else:
            SetupDialog(self, i)

    def start(self, b=None):
        ready = [i for i, ln in enumerate(self.lanes) if ln.det is not None]
        if not ready:
            messagebox.showinfo("Start", "No lane is set up yet. Press Setup and mark a lane's target first.",
                                parent=self.root)
            return
        for i in ready:
            self.lanes[i].paused = False
            t = self.firer[i]["timer"]
            self.run[i] = {"state": "Running", "t_end": time.time() + t if t else None}
        self.set_mode("Firer")

    def stop(self, b=None):
        for ln, r in zip(self.lanes, self.run):
            ln.paused = True
            if r["state"] == "Running":
                r.update(state="Stopped", t_end=None)

    def set_mode(self, m):
        self.mode.configure(text=f"Mode : {m}")

    def master_reset(self):
        if not messagebox.askyesno("Mode : Reset", "Reset every lane?\n\nHits and scores go back to zero, and "
                                   "detection starts again from the beginning when you press Start.",
                                   parent=self.root):
            return
        self.stop()
        for ln, r in zip(self.lanes, self.run):
            ln.reset()
            r.update(state="Reset", t_end=None)
        self.set_mode("Reset")

    def change_target(self, i, name):
        ln = self.lanes[i]
        if name == ln.target_name:
            return
        ln.set_target(name, self.cfg["targets"][name])
        for lc in self.cfg["lanes"]:
            if lc["name"] == ln.name:
                lc["target"] = name
        self.save_cfg()
        if ln.cal is not None and ln.src and messagebox.askyesno(
                "Change TGT", f"{ln.name} now scores as {name}.\n\nIf a new sheet was put up, mark it now?",
                parent=self.root):
            self.setup(i)

    def save_cfg(self):
        self.cfg_path.write_text(json.dumps(self.cfg, indent=1))

    def exit(self):
        if messagebox.askyesno("Exit", "Close the Master Control System?", parent=self.root):
            self.root.destroy()
            os._exit(0)  # lane threads and SAM would otherwise hold the process open

    def restart(self):
        if messagebox.askyesno("Restart App", "Restart the Master Control System?", parent=self.root):
            subprocess.Popen([sys.executable, *sys.argv])  # os.execv mangles paths with spaces on Windows
            os._exit(0)

    def backup(self):
        dst = filedialog.asksaveasfilename(parent=self.root, title="Backup DB", defaultextension=".db",
                                           initialfile=f"range_backup_{datetime.now():%Y%m%d_%H%M}.db",
                                           filetypes=[("Database", "*.db")])
        if dst:
            with sqlite3.connect(dst) as d:
                self.db.c.backup(d)
            messagebox.showinfo("Backup DB", f"Trainees and lists saved to\n{dst}", parent=self.root)

    def restore(self):
        src = filedialog.askopenfilename(parent=self.root, title="Restore DB", filetypes=[("Database", "*.db")])
        if not src:
            return
        try:
            s = sqlite3.connect(Path(src).as_uri() + "?mode=ro", uri=True)
            tables = {r[0] for r in s.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"lists", "trainee"} <= tables:
                raise sqlite3.DatabaseError("it is not a backup made by this program")
        except sqlite3.DatabaseError as e:
            messagebox.showerror("Restore DB", f"Cannot restore from that file: {e}", parent=self.root)
            return
        if messagebox.askyesno("Restore DB", "Replace every trainee and list with the backup?", parent=self.root):
            s.backup(self.db.c)
            messagebox.showinfo("Restore DB", "Restored.", parent=self.root)
        s.close()

    # -------------------------------------------------------------- scoring and pictures
    def marks(self, i):
        """[(hit, kind, points, region)]: hit, miss (off the figure) or extra (beyond the rounds; not scored)."""
        ln = self.lanes[i]
        if ln.cal is None:
            return []
        rounds, out = self.firer[i]["rounds"], []
        for k, h in enumerate(ln.snap[1]):
            pts, region = ln.cal.score(h)
            kind = "extra" if rounds and k >= rounds else "miss" if region == "OUT" else "hit"
            out.append((h, kind, pts if kind == "hit" else 0, region))
        return out

    def stats(self, i):
        ln, f, m = self.lanes[i], self.firer[i], self.marks(i)
        on = [h for h, kind, _, _ in m if kind == "hit"]
        t = ln.target
        best = max([s for _, s in t["rings_cm"]] + [(t.get("head") or {}).get("score", 0), t.get("figure_score", 0)])
        group = ln.cal.group_cm(on) if len(on) > 1 else None
        score = sum(p for _, _, p, _ in m)
        # Grouping: the tightest band the group fits in. General: the highest band the score reaches.
        if not t.get("classify", True):
            cls = ""
        elif t.get("exercise", "Grouping") == "General":
            cls = next((lab for lim, lab in sorted(t.get("score_classification", []), key=lambda r: -float(r[0]))
                        if score >= float(lim)), "") if m else ""
        else:
            cls = "" if group is None else next(
                (lab for lim, lab in sorted(t.get("classification", []), key=lambda r: float(r[0]))
                 if group <= float(lim)), "")
        return dict(marks=m, hits=len(on), score=score, group=group, cls=cls,
                    possible=f["rounds"] * best if f["rounds"] else "")

    def stock(self, rel):
        if rel not in self._stock:
            self._stock[rel] = Image.open(self.base / rel).convert("RGB")
        return self._stock[rel]

    def sheet(self, t, cms, w, h, labels=False, pad=True):
        """Target t's sheet picture with hits at their (x, y) cm from the ring centre (y down)."""
        if t.get("picture") and (self.base / t["picture"]).exists():
            img, (cx, cy), (kx, ky) = self.stock(t["picture"]), t["picture_centre_px"], t["picture_px_per_cm"]
        else:  # no picture of this sheet: draw its rings
            kx = ky = 6
            R = max(d for d, _ in t["rings_cm"]) / 2 * kx
            img = Image.new("RGB", (int(2 * R + 80), int((2 * R + 80) * 1.4)), "white")
            cx, cy = img.width / 2, img.height * 0.55
            for dia, _ in t["rings_cm"]:
                r = dia / 2 * kx
                ImageDraw.Draw(img).ellipse([cx - r, cy - r, cx + r, cy + r], outline=(120, 120, 120), width=2)
        return picture(img, [(cx + x * kx, cy + y * ky, kind, p) for x, y, kind, p in cms], w, h, labels, pad)

    def camera_view(self, i):
        """What lane i's camera sees, straightened square-on and stabilised on the target (live, or the
        picture taken at setup)."""
        ln = self.lanes[i]
        if ln.det is None:
            return None, None
        return Image.fromarray(ln.still if ln.snap[0] is None else ln.snap[0]).convert("RGB"), tuple(ln.det.origin)

    def lane_picture(self, i, w, h, labels=False, pad=True, camera=False):
        ln, m = self.lanes[i], self.marks(i)
        if camera:
            img, (ox, oy) = self.camera_view(i)
            return picture(img, [(hh["x"] - ox, hh["y"] - oy, kind, p) for hh, kind, p, _ in m], w, h, labels, pad)
        cms = [(*ln.cal.cm(hh["x"], hh["y"]), kind, p) for hh, kind, p, _ in m]
        return self.sheet(ln.target, cms, w, h, labels, pad)

    def print_session(self, only=None):
        out = self.base / "reports" / f"session_{datetime.now():%Y%m%d_%H%M%S}"
        parts, esc = [], html.escape
        for i in (only if only is not None else range(len(self.lanes))):
            ln, f, st = self.lanes[i], self.firer[i], self.stats(i)
            if only is None and not st["marks"] and not f["name"]:
                continue  # an empty lane is not printed
            out.mkdir(parents=True, exist_ok=True)
            self.lane_picture(i, 420, 560, labels=True, pad=False).save(out / f"lane{i + 1}.png")
            info = [("TraineeID", f["tid"]), ("Name", f["name"]), ("Weapon", f["weapon"]),
                    ("Practice", f["practice"]), ("Rounds", f["rounds"] or ""),
                    ("Range(mts)", f["range"] or ln.target.get("range_m", "")),
                    ("Hits / Fired", f"{st['hits']} / {f['rounds'] or ''}"), ("Score", st["score"]),
                    ("Group", f"{st['group']:.1f} cm" if st["group"] is not None else ""),
                    ("Classification", st["cls"]), ("Possible Score", st["possible"])]
            hits = "".join(f"<tr><td>{h['id']}</td><td>{esc(kind.title())}</td><td>{esc(region)}</td><td>{p}</td></tr>"
                           for h, kind, p, region in st["marks"])
            parts.append(f"<section><h2>LaneId - {i + 1} &middot; {esc(ln.target_name)}</h2>"
                         f"<img src='lane{i + 1}.png'><div><table>"
                         + "".join(f"<tr><th>{a}</th><td>{esc(str(b))}</td></tr>" for a, b in info)
                         + f"</table><table><tr><th>Hit</th><th>Mark</th><th>Region</th><th>Points</th></tr>{hits}"
                           "</table></div></section>")
        if not parts:
            messagebox.showinfo("Current Session Print", "Nothing to print yet: no lane has a firer or a hit.",
                                parent=self.root)
            return
        page = (f"<!doctype html><meta charset='utf-8'><title>Current Session</title><style>"
                "body{font:14px Segoe UI,Arial,sans-serif;margin:24px}section{display:flex;gap:24px;"
                "page-break-inside:avoid;border-top:2px solid #2c4469;padding:12px 0}img{width:300px}"
                "th{text-align:left;padding-right:14px}td{padding-right:14px}table{margin-bottom:12px}</style>"
                f"<body onload='print()'><h1>{esc(self.cfg.get('title', 'Master Control System'))}: "
                f"Current Session</h1><p>Dated : {datetime.now():%d-%m-%Y %H:%M} &middot; Login : "
                f"{esc(getpass.getuser())}</p>{''.join(parts)}")
        (out / "report.html").write_text(page, encoding="utf-8")
        webbrowser.open((out / "report.html").as_uri())

    # -------------------------------------------------------------- refresh
    def show_detail(self, i):
        self.close_detail()
        card, n = self.cards[i], len(self.cards)
        x0, w, aw = card.winfo_x(), card.winfo_width(), self.area.winfo_width()
        x, width = (x0 + w + 8, aw - x0 - w - 8) if i < n / 2 else (0, x0 - 8)
        self.detail = Detail(self, i)
        self.detail.place(x=x, y=0, width=max(width, 400), height=self.area.winfo_height())

    def close_detail(self):
        if self.detail:
            self.detail.destroy()
            self.detail = None

    def tick(self):
        now = time.time()
        for ln, r in zip(self.lanes, self.run):
            if r["t_end"] and now >= r["t_end"]:
                ln.paused = True
                r.update(state="Time up", t_end=None)
        for c in self.cards:
            c.refresh()
        if self.detail:
            self.detail.refresh()
        self.root.after(100 if self.detail and self.detail.mode == "detect" else 200, self.tick)


class Card(tk.Frame):
    """One lane, as in the video: target, lights, Hits / Fired, Change TGT, firer details, score."""
    ROWS = ("TraineeID", "Name", "Weapon", "Practice", "Rounds", "Session State", "Range(mts)", "Timer (Sec.)")

    def __init__(self, app, i, thumb):
        super().__init__(app.area, bg=CARD, highlightthickness=1, highlightbackground=EDGE)
        self.app, self.i, self.lane, self.thumb, self.key, self.down_t = app, i, app.lanes[i], thumb, None, None
        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x", padx=5, pady=5)
        self.pic = tk.Label(top, bg="white", bd=0, cursor="hand2")
        self.pic.grid(row=0, column=0)
        self.pic.bind("<Button-1>", lambda e: app.show_detail(i))
        side = tk.Frame(top, bg=CARD)
        side.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        top.columnconfigure(1, weight=1)
        self.light = {}
        for k, name in enumerate(("TGT", "CAM", "DET", "SAM")):
            tk.Label(side, text=name, bg=CARD, fg=TEXT, font=F(9)).grid(row=k // 2, column=2 * (k % 2), sticky="e",
                                                                        pady=5)
            self.light[name] = tk.Label(side, bg=CARD, bd=0)
            self.light[name].grid(row=k // 2, column=2 * (k % 2) + 1, sticky="w", padx=(1, 4))
        box = tk.Frame(side, bg=INFO, highlightthickness=1, highlightbackground=EDGE)
        box.grid(row=2, column=0, columnspan=4, sticky="nsew", pady=(6, 0))
        side.rowconfigure(2, weight=1)
        tk.Label(box, text="Hits / Fired", bg=INFO, fg=TEXT, font=F(9)).pack(pady=(8, 0))
        self.hits = tk.Label(box, text="/", bg=INFO, fg=TEXT, font=F(12, True))
        self.hits.pack(pady=(2, 8))
        row = tk.Frame(self, bg=CARD)
        row.pack(fill="x", padx=8, pady=(2, 8))
        tk.Label(row, text="Change TGT", bg=CARD, fg=TEXT, font=F(10)).pack(side="left")
        self.tgt = ttk.Combobox(row, values=list(app.cfg["targets"]), state="readonly", width=8, font=F(10))
        self.tgt.set(self.lane.target_name)
        self.tgt.pack(side="left", padx=(10, 0), fill="x", expand=True)
        self.tgt.bind("<<ComboboxSelected>>", lambda e: app.change_target(i, self.tgt.get()))
        info = tk.Frame(self, bg=INFO, highlightthickness=1, highlightbackground=EDGE)
        info.pack(fill="x", padx=5, pady=(0, 5))
        head = tk.Frame(info, bg=INFO)
        head.pack(fill="x", pady=(6, 8))
        lid = tk.Label(head, text=f"LaneId - {i + 1}", bg=INFO, fg=LINK, font=F(9), cursor="hand2")
        lid.pack(side="left", expand=True)
        lid.bind("<Button-1>", lambda e: FirerDialog(app, i))
        self.mode = tk.Label(head, text="Custom", bg=INFO, fg=TEXT, font=F(9))
        self.mode.pack(side="left", expand=True)
        self.vals = self._rows(info, INFO, self.ROWS, (0, 26))
        score = tk.Frame(self, bg=SCORE, highlightthickness=1, highlightbackground=EDGE)
        score.pack(fill="x", padx=5, pady=(0, 5))
        self.vals.update(self._rows(score, SCORE, ("Score", "Classification", "Possible Score"), (6, 22)))

    @staticmethod
    def _rows(parent, bg, names, pad):
        g = tk.Frame(parent, bg=bg)
        g.pack(fill="x", padx=8, pady=pad)
        out = {}
        for r, name in enumerate(names):
            tk.Label(g, text=name, bg=bg, fg=TEXT, font=F(9)).grid(row=r, column=0, sticky="w", pady=2)
            tk.Label(g, text=":", bg=bg, fg=TEXT, font=F(9)).grid(row=r, column=1, padx=(14, 6))
            out[name] = tk.Label(g, text="", bg=bg, fg=TEXT, font=F(9, True), anchor="w")
            out[name].grid(row=r, column=2, sticky="w")
        return out

    def refresh(self):
        app, ln, i = self.app, self.lane, self.i
        view, hits, status = ln.snap
        run, f, st = app.run[i], app.firer[i], app.stats(i)
        cam = ln.src is not None and ln.raw is not None and (not ln.src.live or time.time() - ln.raw_t < 3)
        running = run["state"] == "Running"
        # Target Down: the target has been out of view for a second while firing (lowered, fallen, torn away)
        self.down_t = (self.down_t or time.time()) if running and status == "NO TARGET" else None
        down = self.down_t is not None and time.time() - self.down_t >= 1
        key = (len(hits), ln.cal is not None, ln.target_name, f["rounds"], id(ln.target), down)
        if key != self.key:
            self.key = key
            im = app.lane_picture(i, self.thumb, self.thumb)
            if down:
                d, c = ImageDraw.Draw(im), self.thumb / 2
                marker(d, c, c - 8, "down", self.thumb // 5)
                d.text((c, c + self.thumb // 5 + 4), "TARGET DOWN", fill=MARK["down"], font=pil_font(14), anchor="mt",
                       stroke_width=3, stroke_fill="white")
            self.img = photo(im)
            self.pic.configure(image=self.img)
        for name, kind in (("CAM", "ok" if cam else "bad"),
                           ("TGT", "bad" if ln.cal is None or status == "NO TARGET" else "ok"),
                           ("DET", "bad" if not running or ln.det is None else "ok" if status == "LIVE" else "warn"),
                           ("SAM", "ok" if ln.outliner else "bad")):
            self.light[name].configure(image=app.lights[kind])
        state = ("No camera" if ln.src is None else "Not set up" if ln.det is None else
                 STATE.get(status, status.title()) if running and status != "LIVE" else run["state"])
        timer = max(0, int(run["t_end"] - time.time())) if run["t_end"] else f["timer"] or ""
        vals = {"TraineeID": f["tid"], "Name": f["name"], "Weapon": f["weapon"],
                "Practice": f["practice"] if f["name"] else "", "Rounds": f["rounds"] or "", "Session State": state,
                "Range(mts)": f["range"] or ln.target.get("range_m", ""), "Timer (Sec.)": timer, "Score": st["score"] if st["marks"] else "",
                "Classification": st["cls"], "Possible Score": st["possible"]}
        for k, v in vals.items():
            if self.vals[k].cget("text") != str(v)[:24]:
                self.vals[k].configure(text=str(v)[:24])
        self.hits.configure(text=f"{st['hits'] if st['marks'] or f['rounds'] else ''} / {f['rounds'] or ''}")
        self.mode.configure(text=f["practice"] or "Custom")


class Detail(tk.Frame):
    """A lane's target, large, over the other cards (as when a target is clicked in the video)."""

    VIEWS = (("target", "Target view"), ("camera", "Camera view"), ("detect", "Detection view"))

    def __init__(self, app, i):
        super().__init__(app.area, bg=NAVY)
        self.app, self.i, self.key, self.mode = app, i, None, "target"
        bar = tk.Frame(self, bg=NAVY)
        bar.pack(fill="x", padx=12, pady=(8, 4))
        self.head = tk.Label(bar, bg=NAVY, fg="white", font=F(11, True))
        self.head.pack(side="left")
        self.links = {}
        for text, cmd in (("Close", app.close_detail), ("Print", lambda: app.print_session([i])),
                          *((t, lambda m=m: self.show(m)) for m, t in reversed(self.VIEWS))):
            lab = tk.Label(bar, text=text, bg=NAVY, fg="white", font=F(10, True), cursor="hand2", padx=8)
            lab.pack(side="right")
            lab.bind("<Button-1>", lambda e, c=cmd: c())
            self.links[text] = lab
        self.pic = tk.Label(self, bg=NAVY, bd=0)
        self.pic.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.show("target")

    def show(self, mode):
        """Target view (scored sheet), Camera view (what the camera sees) or Detection view (each step)."""
        if mode == "camera" and self.app.camera_view(self.i)[0] is None:
            return  # nothing from the camera yet
        if mode == "detect" and self.app.lanes[self.i].det is None:
            return  # lane not set up
        self.mode, self.key = mode, None
        for m, t in self.VIEWS:
            self.links[t].configure(fg="#ffd54a" if m == mode else "white", font=F(10, True, m == mode))

    def refresh(self):
        app, ln = self.app, self.app.lanes[self.i]
        st = app.stats(self.i)
        self.head.configure(text=f"LaneId - {self.i + 1}   ·   {ln.target_name}   ·   Hits {st['hits']} / "
                                 f"{app.firer[self.i]['rounds'] or '-'}   ·   Score {st['score']}"
                                 + (f"   ·   Group {st['group']:.1f} cm" if st["group"] is not None else ""))
        w, h = self.pic.winfo_width() - 4, self.pic.winfo_height() - 4
        live = {"camera": id(ln.snap[0]), "detect": id(ln.det.steps) if ln.det else 0}.get(self.mode, 0)
        key = (len(ln.snap[1]), w, h, self.mode, live, id(ln.target))
        if w > 50 and h > 50 and key != self.key:
            self.key = key
            im = detection_picture(ln.det, w, h) if self.mode == "detect" and ln.det else \
                app.lane_picture(self.i, w, h, labels=True, pad=False, camera=self.mode == "camera")
            self.img = photo(im)
            self.pic.configure(image=self.img)


# ------------------------------------------------------------------ dialogs
class Dialog(tk.Toplevel):
    def __init__(self, app, title):
        super().__init__(app.root, bg=NAVY)
        self.app = app
        self.title(title)
        self.transient(app.root)
        self.resizable(False, False)
        self.bind("<Escape>", lambda e: self.destroy())
        self.withdraw()  # shown once built, centred over the main window
        self.after_idle(self._centre)

    def _centre(self):
        r = self.app.root
        self.update_idletasks()  # the size is only known once the contents are laid out
        x = r.winfo_rootx() + (r.winfo_width() - self.winfo_reqwidth()) // 2
        y = r.winfo_rooty() + max(0, (r.winfo_height() - self.winfo_reqheight()) // 3)
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.deiconify()
        self.focus_set()


def lbl(parent, text, size=10, underline=False):
    return tk.Label(parent, text=text, bg=NAVY, fg="white", font=F(size, True, underline))


def put(w, v):
    if isinstance(w, ttk.Combobox):
        w.set(v)
    else:
        w.delete(0, "end")
        w.insert(0, str(v))


def buttons(parent, *items):
    b = tk.Frame(parent, bg=NAVY)
    b.pack(pady=(4, 14))
    for text, cmd in items:
        ttk.Button(b, text=text, command=cmd).pack(side="left", padx=5)


class Form(tk.Frame):
    """Label : field rows, white on navy, as in the video's dialogs."""

    def __init__(self, parent):
        super().__init__(parent, bg=NAVY)
        self.pack(padx=18, pady=10)
        self.r = 0

    def _row(self, label, w):
        lbl(self, label).grid(row=self.r, column=0, sticky="e", padx=(0, 12), pady=4)
        w.grid(row=self.r, column=1, sticky="w", pady=4)
        self.r += 1
        return w

    def entry(self, label, value=""):
        e = tk.Entry(self, font=F(10), width=30, relief="flat")
        put(e, value)
        return self._row(label, e)

    def combo(self, label, values, value="", readonly=False):
        c = ttk.Combobox(self, values=values, font=F(10), width=28, state="readonly" if readonly else "normal")
        c.set(value)
        return self._row(label, c)

    def spin(self, label, value, top):
        s = tk.Spinbox(self, from_=0, to=top, font=F(10), width=8, relief="flat")
        put(s, value)
        return self._row(label, s)


def editable(tree, cols):
    """Double-click a cell in one of cols (0-based) to type a new value; cells showing "—" stay fixed."""
    def edit(e):
        row, col = tree.identify_row(e.y), tree.identify_column(e.x)
        if not row or int(col[1:]) - 1 not in cols or tree.set(row, col) == "—":
            return
        x, y, w, h = tree.bbox(row, col)
        ent = tk.Entry(tree, font=F(10), relief="flat")
        ent.place(x=x, y=y, width=w, height=h)
        put(ent, tree.set(row, col))
        ent.select_range(0, "end")
        ent.focus_set()

        def done(_=None):
            if ent.winfo_exists():
                tree.set(row, col, ent.get().strip())
                ent.destroy()
        ent.bind("<Return>", done)
        ent.bind("<FocusOut>", done)
        ent.bind("<Escape>", lambda _: (ent.destroy(), "break")[1])
    tree.bind("<Double-1>", edit)


class SetupDialog(Dialog):
    """Mark a lane's target on its camera picture: a box just inside the sheet, the ring centre, the outer
    ring's top / right / bottom / left, the head centre, then the outline of the figure."""

    def __init__(self, app, i):
        super().__init__(app, f"Setup - {app.lanes[i].name}")
        self.ln = ln = app.lanes[i]
        self.shot = ln.raw.copy()
        fh, fw = self.shot.shape[:2]
        self.s = min(1100 / fw, (app.root.winfo_screenheight() - 240) / fh)
        rgb = cv2.cvtColor(self.shot, cv2.COLOR_GRAY2RGB if self.shot.ndim == 2 else cv2.COLOR_BGR2RGB)
        self.img = photo(Image.fromarray(rgb).resize((round(fw * self.s), round(fh * self.s)), Image.LANCZOS))
        self.help = lbl(self, "", 11)
        self.help.pack(anchor="w", padx=14, pady=8)
        self.cv = tk.Canvas(self, width=self.img.width(), height=self.img.height(), highlightthickness=0,
                            cursor="crosshair")
        self.cv.pack(padx=14)
        self.cv.create_image(0, 0, image=self.img, anchor="nw")
        buttons(self, ("Undo", self.undo), ("Done", self.done), ("Cancel", self.destroy))
        D = max(d for d, _ in ln.target["rings_cm"])
        self.names = ["CENTRE of the rings", f"TOP of the {D:g} cm ring", f"RIGHT of the {D:g} cm ring",
                      f"BOTTOM of the {D:g} cm ring", f"LEFT of the {D:g} cm ring", "CENTRE of the head"]
        self.box, self.pts, self.fig, self.drag = None, [], [], None
        self.cv.bind("<ButtonPress-1>", self.press)
        self.cv.bind("<B1-Motion>", self.move)
        self.cv.bind("<ButtonRelease-1>", self.release)
        self.bind("<Return>", lambda e: self.done())
        self.bind("<BackSpace>", lambda e: self.undo())
        self.draw()

    def press(self, e):
        p = (e.x / self.s, e.y / self.s)
        if self.box is None:
            self.drag = [e.x, e.y, e.x, e.y]
        elif len(self.pts) < 6:
            self.pts.append(p)
        else:
            self.fig.append(p)
        self.draw()

    def move(self, e):
        if self.drag:
            self.drag[2:] = [e.x, e.y]
            self.draw()

    def release(self, e):
        if self.drag:
            x0, y0, x1, y1 = (v / self.s for v in self.drag)
            self.drag = None
            if abs(x1 - x0) >= 50 and abs(y1 - y0) >= 50:
                self.box = [round(min(x0, x1)), round(min(y0, y1)), round(abs(x1 - x0)), round(abs(y1 - y0))]
            self.draw()

    def undo(self):
        if self.fig:
            self.fig.pop()
        elif self.pts:
            self.pts.pop()
        else:
            self.box = None
        self.draw()

    def draw(self):
        cv, s = self.cv, self.s
        cv.delete("m")
        if self.drag:
            cv.create_rectangle(*self.drag, outline="yellow", width=2, dash=(4, 3), tags="m")
        if self.box:
            x, y, w, h = (v * s for v in self.box)
            cv.create_rectangle(x, y, x + w, y + h, outline="yellow", width=2, tags="m")
        for k, (x, y) in enumerate(self.pts):
            cv.create_oval(x * s - 4, y * s - 4, x * s + 4, y * s + 4, fill="red", outline="white", tags="m")
            cv.create_text(x * s + 8, y * s - 8, text=str(k + 1), fill="yellow", font=F(10, True), tags="m")
        if len(self.fig) > 1:
            cv.create_line(*[v * s for p in self.fig + self.fig[:1] * (len(self.fig) > 2) for v in p],
                           fill="#00ff66", width=2, tags="m")
        for x, y in self.fig:
            cv.create_oval(x * s - 3, y * s - 3, x * s + 3, y * s + 3, fill="#00ff66", outline="", tags="m")
        self.help.configure(
            text="Step 1 of 3:  drag a box just inside the target sheet" if self.box is None else
            f"Step 2 of 3:  click the {self.names[len(self.pts)]}, as it looks on screen   ({len(self.pts) + 1}/6)"
            if len(self.pts) < 6 else
            "Step 3 of 3:  click all round the edge of the figure (head and body), then Done.   "
            "Undo removes a point; Done with no outline: only the rings and the head score")

    def done(self):
        if self.box is None or len(self.pts) < 6:
            messagebox.showinfo("Setup", "Mark the box and the six points first.", parent=self)
            return
        ln = self.ln
        g = self.shot if self.shot.ndim == 2 else cv2.cvtColor(self.shot, cv2.COLOR_BGR2GRAY)
        ln.cfile.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(ln.mfile), g)
        r1 = lambda ps: [[round(x, 1), round(y, 1)] for x, y in ps]  # noqa: E731
        ln.cfile.write_text(json.dumps({"roi": self.box, "points": r1(self.pts),
                                        "figure": r1(self.fig) if len(self.fig) > 2 else []}))
        try:
            ln.load()
        except ValueError as e:  # the six points do not make a usable ring
            messagebox.showerror("Setup", f"Could not use those points ({e}). Please mark them again.", parent=self)
            return
        if ln.cal.fit_mm is None or ln.cal.fit_mm > 3:
            messagebox.showwarning("Setup", "The printed rings could not be matched to your clicks"
                                   + ("" if ln.cal.fit_mm is None else f" (off by {ln.cal.fit_mm:.0f} mm)")
                                   + ". Scores rest on the clicks alone, which is fine only for a camera square-on "
                                   "to the target. Setup again and click exactly on the outer ring.", parent=self)
        self.destroy()


class FirerDialog(Dialog):
    """Put a firer on a lane: who, with what, which practice, how many rounds, the range and a time limit."""

    def __init__(self, app, i):
        super().__init__(app, f"LaneId - {i + 1}")
        self.i, f = i, app.firer[i]
        self.people = {f"{t['tid']} - {t['name']}": t for t in app.db.trainees()}
        g = Form(self)
        self.who = g.combo("Trainee", list(self.people), f"{f['tid']} - {f['name']}" if f["tid"] else f["name"])
        self.who.bind("<<ComboboxSelected>>", self.picked)
        self.weapon = g.combo("Weapon", app.db.items("weapon"), f["weapon"])
        self.practice = g.combo("Practice", PRACTICES, f["practice"])
        self.rounds = g.spin("Rounds", f["rounds"], 100)
        self.range = g.entry("Range(mts)", f["range"])
        self.timer = g.spin("Timer (Sec.)", f["timer"], 3600)
        buttons(self, ("Save", self.save), ("Clear", self.clear), ("Reset Lane", self.reset_lane),
                ("Close", self.destroy))

    def picked(self, _=None):
        t = self.people.get(self.who.get())
        if t and t["weapon"]:
            self.weapon.set(t["weapon"])

    def save(self):
        try:
            rounds, timer = int(self.rounds.get() or 0), int(self.timer.get() or 0)
        except ValueError:
            messagebox.showerror("LaneId", "Rounds and Timer must be whole numbers.", parent=self)
            return
        who = self.who.get().strip()
        t = self.people.get(who, {"tid": "", "name": who})
        self.app.firer[self.i] = dict(tid=t["tid"], name=t["name"], weapon=self.weapon.get().strip(),
                                      practice=self.practice.get().strip() or "Custom", rounds=max(0, rounds),
                                      range=self.range.get().strip(), timer=max(0, timer))
        self.app.lanes[self.i].trainee = t["tid"] or t["name"]
        self.destroy()

    def clear(self):
        self.app.firer[self.i] = blank_firer()
        self.app.lanes[self.i].trainee = ""
        self.destroy()

    def reset_lane(self):
        if messagebox.askyesno("Reset Lane", f"Reset LaneId - {self.i + 1}? Its hits and score go back to zero and "
                               "detection starts again from the beginning.", parent=self):
            self.app.lanes[self.i].reset()


class TraineeDialog(Dialog):
    FIELDS = (("Company", "company"), ("TraineeID", "tid"), ("Name", "name"), ("Rank", "rank"),
              ("Weapon", "weapon"), ("Batch", "batch"), ("Firing Position", "position"))

    def __init__(self, app):
        super().__init__(app, "Trainee")
        lbl(self, "Select a trainee to edit").pack(anchor="w", padx=18, pady=(12, 4))
        self.tree = ttk.Treeview(self, columns=("tid", "name", "rank", "company"), show="headings", height=8)
        for c, t, w in (("tid", "TraineeID", 110), ("name", "Name", 210), ("rank", "Rank", 120),
                        ("company", "Company", 150)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w)
        self.tree.pack(padx=18)
        self.tree.bind("<<TreeviewSelect>>", self.pick)
        head = tk.Frame(self, bg=NAVY)
        head.pack(fill="x", padx=18, pady=(14, 0))
        lbl(head, "Add New trainee", 11).pack(side="left", expand=True)
        up = lbl(head, "Upload from file", 9, underline=True)
        up.configure(cursor="hand2")
        up.pack(side="right")
        up.bind("<Button-1>", lambda e: self.upload())
        g = Form(self)
        self.w = {key: g.entry(label) if key in ("tid", "name") else g.combo(label, app.db.items(key))
                  for label, key in self.FIELDS}
        buttons(self, ("Save", self.save), ("Clear", self.clear), ("Delete", self.delete), ("Close", self.destroy))
        self.load()

    def load(self):
        self.tree.delete(*self.tree.get_children())
        self.people = {t["tid"]: t for t in self.app.db.trainees()}
        for t in self.people.values():
            self.tree.insert("", "end", iid=t["tid"], values=(t["tid"], t["name"], t["rank"], t["company"]))

    def pick(self, _=None):
        for iid in self.tree.selection():
            for k, w in self.w.items():
                put(w, self.people[iid][k] or "")

    def save(self):
        t = {k: w.get().strip() for k, w in self.w.items()}
        if not t["tid"] or not t["name"]:
            messagebox.showerror("Trainee", "TraineeID and Name are needed.", parent=self)
            return
        self.app.db.save_trainee(t)
        self.load()

    def clear(self):
        for w in self.w.values():
            put(w, "")

    def delete(self):
        tid = self.w["tid"].get().strip()
        if tid in self.people and messagebox.askyesno("Trainee", f"Delete trainee {tid}?", parent=self):
            self.app.db.run("DELETE FROM trainee WHERE tid=?", tid)
            self.load()
            self.clear()

    def upload(self):
        p = filedialog.askopenfilename(parent=self, title="Upload trainees (CSV)", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        names = {label.lower(): key for label, key in self.FIELDS} | {key: key for _, key in self.FIELDS}
        n = 0
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                t = dict.fromkeys(DB.COLS, "")
                for col, v in row.items():
                    if names.get((col or "").strip().lower()):
                        t[names[col.strip().lower()]] = (v or "").strip()
                if t["tid"] and t["name"]:
                    self.app.db.save_trainee(t)
                    n += 1
        self.load()
        messagebox.showinfo("Trainee", f"{n} trainee(s) uploaded. A file needs TraineeID and Name columns; "
                            "Rank, Company, Weapon, Batch and Firing Position are optional.", parent=self)


class ListDialog(Dialog):
    """Company, Batch, Firing Position, Weapon Details, Rank Details: one list each."""

    def __init__(self, app, title, kind):
        super().__init__(app, title)
        self.kind = kind
        g = Form(self)
        self.pick = g.combo(title.replace(" Details", ""), [], readonly=True)
        self.pick.bind("<<ComboboxSelected>>", lambda e: put(self.name, self.pick.get()))
        self.name = g.entry("Name")
        buttons(self, ("Add", self.add), ("Update", self.rename), ("Delete", self.delete), ("Close", self.destroy))
        self.load()

    def load(self, keep=""):
        self.pick.configure(values=self.app.db.items(self.kind))
        self.pick.set(keep)
        put(self.name, keep)

    def add(self):
        if self.name.get().strip():
            self.app.db.run("INSERT OR IGNORE INTO lists VALUES (?,?)", self.kind, self.name.get().strip())
            self.load(self.name.get().strip())

    def rename(self):
        old, new = self.pick.get(), self.name.get().strip()
        if old and new:
            try:
                self.app.db.run("UPDATE lists SET name=? WHERE kind=? AND name=?", new, self.kind, old)
            except sqlite3.IntegrityError:
                messagebox.showerror(self.title(), f"{new} is already in the list.", parent=self)
                return
            self.load(new)

    def delete(self):
        old = self.pick.get()
        if old and messagebox.askyesno(self.title(), f"Delete {old}?", parent=self):
            self.app.db.run("DELETE FROM lists WHERE kind=? AND name=?", self.kind, old)
            self.load()


class RegionDialog(Dialog):
    """Target - Region Scores: what each part of a sheet scores, and how a group is classified."""

    def __init__(self, app):
        super().__init__(app, "Target - Region Scores")
        top = tk.Frame(self, bg=NAVY)
        top.pack(fill="x", padx=18, pady=(12, 0))
        left = tk.Frame(top, bg=NAVY)
        left.pack(side="left", anchor="n")
        row = tk.Frame(left, bg=NAVY)
        row.pack(anchor="w")
        lbl(row, "Target").pack(side="left", padx=(0, 10))
        self.tgt = ttk.Combobox(row, values=list(app.cfg["targets"]), state="readonly", width=14, font=F(10))
        self.tgt.pack(side="left")
        self.tgt.bind("<<ComboboxSelected>>", lambda e: self.load())
        lbl(row, "Range (mts)").pack(side="left", padx=(18, 10))
        self.range = tk.Entry(row, font=F(10), width=7, relief="flat")
        self.range.pack(side="left")
        row = tk.Frame(left, bg=NAVY)
        row.pack(anchor="w", pady=(10, 0))
        lbl(row, "Type of Exercise").pack(side="left", padx=(0, 10))
        self.exercise, self.classify = tk.StringVar(value="Grouping"), tk.BooleanVar(value=True)
        for ex in ("General", "Grouping"):
            ttk.Radiobutton(row, text=ex, value=ex, variable=self.exercise, style="Navy.TRadiobutton",
                            command=self.switch).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(row, text="Classification", variable=self.classify, style="Navy.TCheckbutton").pack(
            side="left", padx=(12, 0))
        box = tk.LabelFrame(left, text="REGION SCORES", bg=NAVY, fg="white", font=F(10, True), padx=8, pady=6)
        box.pack(anchor="w", pady=(12, 0))
        self.regions = ttk.Treeview(box, columns=("region", "size", "score"), show="headings", height=7)
        for c, t, w in (("region", "Region", 190), ("size", "Size (cm)", 90), ("score", "Points per hit", 100)):
            self.regions.heading(c, text=t)
            self.regions.column(c, width=w)
        self.regions.pack()
        editable(self.regions, {1, 2})
        box2 = self.box2 = tk.LabelFrame(left, bg=NAVY, fg="white", font=F(10, True), padx=8, pady=6)
        box2.pack(anchor="w", pady=(12, 0))
        self.classes = ttk.Treeview(box2, columns=("upto", "label"), show="headings", height=5)
        for c, t, w in (("upto", "", 130), ("label", "Classification", 220)):
            self.classes.heading(c, text=t)
            self.classes.column(c, width=w)
        self.classes.pack()
        editable(self.classes, {0, 1})
        b = tk.Frame(box2, bg=NAVY)
        b.pack(anchor="e", pady=(6, 0))
        ttk.Button(b, text="Add row", command=lambda: self.classes.insert("", "end", values=("", ""))).pack(
            side="left", padx=4)
        ttk.Button(b, text="Remove row", command=lambda: self.classes.delete(*self.classes.selection())).pack(
            side="left")
        lbl(left, "Double-click a size, score or classification to change it.", 9).pack(anchor="w", pady=(8, 0))
        self.pic = tk.Label(top, bg=NAVY)
        self.pic.pack(side="left", padx=(20, 0), anchor="n")
        buttons(self, ("Save", self.save), ("Close", self.destroy))
        self.tgt.set(app.lanes[0].target_name if app.lanes else next(iter(app.cfg["targets"])))
        self.load()

    def load(self):
        t = self.app.cfg["targets"][self.tgt.get()]
        self.regions.delete(*self.regions.get_children())
        for k, (d, s) in enumerate(sorted(t["rings_cm"])):
            self.regions.insert("", "end", iid=f"ring{k}", values=(f"Ring {k + 1} (diameter)", f"{d:g}", s))
        if t.get("head"):
            self.regions.insert("", "end", iid="head",
                                values=("Head (radius)", f"{t['head']['radius_cm']:g}", t["head"]["score"]))
        self.regions.insert("", "end", iid="figure",
                            values=("Rest of the figure", "—", t.get("figure_score", t.get("outside_score", 0))))
        self.regions.insert("", "end", iid="outside", values=("Off the figure", "—", t.get("outside_score", 0)))
        put(self.range, t.get("range_m", ""))
        self.classify.set(t.get("classify", True))
        # one table per exercise type: a group size and a score are different numbers
        self.tables = {ex: [[f"{float(a):g}", b] for a, b in sorted(t.get(key, []), key=lambda r: k * float(r[0]))]
                       for ex, key, k in (("Grouping", "classification", 1), ("General", "score_classification", -1))}
        self.shown = None
        self.exercise.set(t.get("exercise", "Grouping"))
        self.switch()
        self.img = photo(self.app.sheet(t, [], 240, 420, pad=False))
        self.pic.configure(image=self.img)

    def switch(self):
        if self.shown:  # keep what was typed in the table being hidden
            self.tables[self.shown] = [list(self.classes.item(i, "values")) for i in self.classes.get_children()]
        ex = self.shown = self.exercise.get()
        self.box2.configure(text=f"{ex.upper()} SCORE CLASSIFICATION")
        self.classes.heading("upto", text="Score at least" if ex == "General" else "Group up to (cm)")
        self.classes.delete(*self.classes.get_children())
        for row in self.tables[ex]:
            self.classes.insert("", "end", values=row)

    def save(self):
        name = self.tgt.get()
        self.switch()  # collects the table on show
        t, rings = dict(self.app.cfg["targets"][name]), []
        num = lambda v: int(float(v)) if float(v).is_integer() else float(v)  # noqa: E731
        try:
            for iid in self.regions.get_children():
                _, size, score = self.regions.item(iid, "values")
                score = int(float(score))
                if iid.startswith("ring"):
                    rings.append([num(size), score])
                elif iid == "head":
                    t["head"] = {"radius_cm": num(size), "score": score}
                elif iid == "figure":
                    t["figure_score"] = score
                else:
                    t["outside_score"] = score
            if min(d for d, _ in rings) <= 0 or len({d for d, _ in rings}) < len(rings):
                raise ValueError("ring sizes must be above 0 and all different")
            tables = {ex: sorted(([num(a), str(b).strip()] for a, b in rows if str(a).strip() or str(b).strip()),
                                 key=lambda r: r[0]) for ex, rows in self.tables.items()}
            rng = self.range.get().strip()
            if rng and num(rng) <= 0:
                raise ValueError("range must be above 0")
        except ValueError as e:
            messagebox.showerror("Target - Region Scores", f"Please check the numbers ({e}).", parent=self)
            return
        t["rings_cm"], t["classification"], t["score_classification"] = \
            sorted(rings), tables["Grouping"], tables["General"]
        t["range_m"], t["exercise"], t["classify"] = num(rng) if rng else "", self.exercise.get(), self.classify.get()
        self.app.cfg["targets"][name] = t
        self.app.save_cfg()
        for ln in self.app.lanes:
            if ln.target_name == name:
                ln.set_target(name, t)
        self.load()
        messagebox.showinfo("Target - Region Scores", f"{name} saved. Hits already on the lanes are re-scored.",
                            parent=self)


class ReviewDialog(Dialog):
    """After Action Review: any lane's earlier session, its hits on the target and in a table."""

    def __init__(self, app):
        super().__init__(app, "After Action Review")
        log = app.base / "hits.csv"
        with (log.open(newline="") if log.exists() else open(os.devnull)) as fh:
            self.rows = list(csv.DictReader(fh))
        top = tk.Frame(self, bg=NAVY)
        top.pack(fill="x", padx=18, pady=(12, 8))
        lbl(top, "Lane").pack(side="left", padx=(0, 8))
        self.lane = ttk.Combobox(top, values=[ln.name for ln in app.lanes], state="readonly", width=10, font=F(10))
        self.lane.pack(side="left")
        lbl(top, "Session").pack(side="left", padx=(18, 8))
        self.sess = ttk.Combobox(top, state="readonly", width=26, font=F(10))
        self.sess.pack(side="left")
        self.lane.bind("<<ComboboxSelected>>", self.sessions)
        self.sess.bind("<<ComboboxSelected>>", self.show)
        body = tk.Frame(self, bg=NAVY)
        body.pack(padx=18)
        self.pic = tk.Label(body, bg=NAVY)
        self.pic.pack(side="left")
        cols = (("hit", "Hit", 50), ("time", "Time", 90), ("trainee", "Trainee", 110), ("region", "Region", 90),
                ("score", "Score", 60), ("mm", "Ø mm", 60))
        self.tree = ttk.Treeview(body, columns=[c for c, _, _ in cols], show="headings", height=16)
        for c, t, w in cols:
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w)
        self.tree.pack(side="left", padx=(14, 0), fill="y")
        self.total = lbl(self, "")
        self.total.pack(pady=(8, 0))
        buttons(self, ("Close", self.destroy))
        if app.lanes:
            self.lane.set(app.lanes[0].name)
            self.sessions()

    @staticmethod
    def key(r):
        return f"{r['time'][:10]}   session {r['session']}"

    def sessions(self, _=None):
        keys = list(dict.fromkeys(self.key(r) for r in self.rows if r["lane"] == self.lane.get()))
        self.sess.configure(values=keys[::-1])
        self.sess.set(keys[-1] if keys else "")
        self.show()

    def show(self, _=None):
        sel = [r for r in self.rows if r["lane"] == self.lane.get() and self.key(r) == self.sess.get()]
        t = next(ln.target for ln in self.app.lanes if ln.name == self.lane.get())
        cms = [(float(r["x_cm"]), -float(r["y_cm"]), "miss" if r["region"] == "OUT" else "hit", r["score"])
               for r in sel]
        self.img = photo(self.app.sheet(t, cms, 380, 520, labels=True, pad=False))
        self.pic.configure(image=self.img)
        self.tree.delete(*self.tree.get_children())
        for r in sel:
            self.tree.insert("", "end", values=(r["hit"], r["time"][11:], r.get("trainee", ""), r["region"],
                                                r["score"], r["diameter_mm"]))
        self.total.configure(text=f"{len(sel)} hit(s)   ·   score {sum(int(r['score']) for r in sel)}" if sel else
                             "No hits recorded for this lane yet.")


def main(path="lanes.json"):
    cfg = json.loads(Path(path).read_text())
    dcfg = {**DEFAULTS, **cfg.get("detector", {})}
    base = Path(path).resolve().parent
    outliner = None
    if dcfg["sam_model"]:
        print(f"Loading SAM 2.1 hole outliner ({dcfg['sam_model']})...", flush=True)
        try:
            outliner = HoleOutliner(dcfg["sam_model"])
        except Exception as e:  # packages missing, no internet on first run, wrong folder
            print(f"SAM 2.1 not available ({e}); holes are outlined from the change map", flush=True)
    lanes = [Lane(lc, cfg["targets"][lc.get("target", "Fig11")], dcfg, base, outliner) for lc in cfg["lanes"]]
    root = tk.Tk()
    App(root, path, cfg, lanes)
    if sys.platform == "win32":
        root.state("zoomed")
    else:
        root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight() - 80}+0+0")
    root.mainloop()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lanes.json")
