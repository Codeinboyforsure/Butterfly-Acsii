"""
butterfly.py - ASCII blue-morpho butterfly that hatches from a chrysalis.

Timeline (loops every 17 s)
    0 - 1.2 s   a tiny speck grows
    1.2 - 4.8   glowing chrysalis (segmented, pulsing, swaying)
    4.8 - 8.8   chrysalis erodes into a blue particle cloud, cloud condenses into a butterfly
    8.8 - 15    wings unfold and flap, body yaws, butterfly drifts towards your cursor
    15 - 17     butterfly dissolves back into dust, then it starts over

Install:  pip install numpy pygame pillow
Run:      python butterfly.py
Keys:     ESC quit | R restart | S screenshot
"""

import math
import time

import numpy as np

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
GW, GH = 6, 10                 # glyph cell in pixels
COLS, ROWS = 160, 76           # grid  ->  960 x 760 window
W, H = COLS * GW, ROWS * GH
FPS = 60
CYCLE = 17.0
RAMP_CANDIDATES = " .'`,:;-~_=+*xcozeaXO#%&8MW$@"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hash(ix, iy, seed=0.0):
    n = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453123
    return n - np.floor(n)


def vnoise(x, y, seed=0.0):
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(xi, yi, seed), _hash(xi + 1, yi, seed)
    c, d = _hash(xi, yi + 1, seed), _hash(xi + 1, yi + 1, seed)
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0, 1)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


def lerp3(a, b, t):
    t = t[..., None]
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


# ----------------------------------------------------------------------------
# Static grids / noise
# ----------------------------------------------------------------------------
_cc, _rr = np.meshgrid(np.arange(COLS), np.arange(ROWS))
GX = ((_cc + 0.5) * GW - W / 2) / (W / 2)
GY = ((_rr + 0.5) * GH - H / 2) / (W / 2)
_B = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16.0
BAYER = np.tile(_B, (ROWS // 4 + 1, COLS // 4 + 1))[:ROWS, :COLS]
N_HASH = _hash(_cc * 1.0, _rr * 1.0, 21.0)                       # per-cell random
N_FORM = 0.55 * N_HASH + 0.45 * np.clip(np.hypot(GX, GY) / 0.75, 0, 1)   # centre-out dissolve order


# ----------------------------------------------------------------------------
# Timeline
# ----------------------------------------------------------------------------
def timeline(tt):
    """Returns dict of animation parameters for time tt in [0, CYCLE)."""
    seed = smoothstep(0.0, 1.2, tt)
    chrys = seed * (1 - smoothstep(4.8, 6.8, tt))
    cloud = math.exp(-((tt - 6.3) / 1.0) ** 2) + 0.8 * math.exp(-((tt - 15.7) / 0.9) ** 2)
    m = float(smoothstep(6.0, 8.8, tt) - smoothstep(15.0, 17.0, tt))
    u = float(smoothstep(7.6, 9.6, tt))
    wave = 0.55 + 0.5 * math.cos(2 * math.pi * 0.8 * max(tt - 9.6, 0)) * 0.5 * 2 * 0.5
    f = 1.45 * (1 - u) + (0.05 + 0.5 * (1 + math.cos(2 * math.pi * 0.8 * max(tt - 9.6, 0)))) * u
    return dict(seed=float(seed), chrys=float(chrys), cloud=float(cloud), m=m, f=f)


# ----------------------------------------------------------------------------
# Elements
# ----------------------------------------------------------------------------
def chrysalis(t, tp, ox, oy):
    sc = 0.15 + 0.85 * tp["seed"]
    pulse = 1 + 0.03 * math.sin(t * 3.0)
    sway = 0.012 * math.sin(t * 1.3)
    s = (GY - oy) / (0.26 * sc * pulse)
    hw = 0.115 * sc * np.clip(1 - np.abs(s) ** 2.2, 0, None) ** 0.75
    x = GX - ox - sway
    mask = (np.abs(s) < 1) & (np.abs(x) < hw) & (hw > 0.004)
    nxs = np.clip(x / np.maximum(hw, 1e-3), -1, 1)
    shade = np.sqrt(np.clip(1 - nxs ** 2, 0, 1))
    seg = 0.5 + 0.5 * np.sin(s * 28 + t * 0.6)
    facet = 0.5 + 0.5 * np.sin(nxs * 5 + s * 9 + t)
    lum = (0.30 + 0.70 * shade) * (0.78 + 0.22 * seg) * (0.85 + 0.15 * facet)
    lum = lum * (1 + 0.25 * np.clip(-nxs * 0.8, 0, 1))                  # rim highlight
    col = lerp3([210, 245, 255], [15, 70, 230], np.clip((s + 1) / 2, 0, 1))
    col = col * lum[..., None]
    vis = mask & (N_HASH < tp["chrys"] * 1.02)                          # erodes cell by cell
    return col, vis


def wing_layer(t, Xc, Yc, c, sign, bright):
    """One wing, drawn by inverse-mapping screen -> wing plane. c = cos(angle)."""
    c = np.sign(c) * max(abs(c), 0.04) if c != 0 else 0.04
    wx = sign * Xc / c
    wy = -Yc
    # forewing: ellipse (centre .28,.30  dir 40deg)  /  hindwing: (centre .20,-.18  dir -30deg)
    a1, a2 = math.radians(40), math.radians(-30)
    dx, dy = wx - 0.28, wy - 0.30
    u1, v1 = dx * math.cos(a1) + dy * math.sin(a1), -dx * math.sin(a1) + dy * math.cos(a1)
    e1 = (u1 / 0.36) ** 2 + (v1 / 0.17) ** 2
    dx, dy = wx - 0.20, wy + 0.18
    u2, v2 = dx * math.cos(a2) + dy * math.sin(a2), -dx * math.sin(a2) + dy * math.cos(a2)
    e2 = (u2 / 0.27) ** 2 + (v2 / 0.17) ** 2
    e = np.minimum(e1, e2)
    mask = (e < 1) & (wx > 0.012)
    d = 1 - np.sqrt(np.clip(e, 0, 1))                                   # 0 at rim, 1 at centre

    hr = np.hypot(wx, wy - 0.05)
    g = np.clip(hr / 0.6, 0, 1)
    col = lerp3([8, 30, 150], [20, 110, 255], np.clip(g * 2, 0, 1))
    col = lerp3(col, [80, 225, 255], np.clip(g * 2 - 1, 0, 1))

    ang = np.arctan2(wy - 0.05, wx)
    vein = (0.5 + 0.5 * np.sin(ang * 22 + hr * 3)) ** 16
    col = col + vein[..., None] * np.array([40, 70, 0], np.float32)
    hatch = 0.5 + 0.5 * np.sin((wx + wy) * 70)
    col = col * (0.78 + 0.22 * hatch)[..., None]

    band = np.exp(-((wx * 0.8 + wy * 0.6 - 0.3 - 0.6 * math.sin(t * 0.7)) ** 2) / 0.02)
    col = col + band[..., None] * np.array([40, 60, 40], np.float32)

    border = 1 - smoothstep(0.05, 0.16, d)                              # dark rim
    col = lerp3(col, [6, 14, 70], border * 0.9)
    speck = (_hash(np.floor(wx * 55), np.floor(wy * 55), 5.0) > 0.78) & (d > 0.04) & (d < 0.20)
    col = np.where(speck[..., None], np.array([225, 245, 255], np.float32), col)
    rim = (d < 0.035)[..., None]
    col = np.where(rim, np.array([110, 215, 255], np.float32), col)

    col = col * bright
    z = wx * 1.0
    return col, mask, z


def body_layer(t, Xc, Yc):
    wy = -Yc
    bm = (Xc / 0.026) ** 2 + ((wy + 0.02) / 0.30) ** 2 < 1
    hm = (Xc / 0.034) ** 2 + ((wy - 0.31) / 0.034) ** 2 < 1
    ant = np.zeros_like(Xc, bool)
    for sgn in (-1, 1):
        for (ax, ay, bx, by) in ((0, 0.33, 0.06, 0.41), (0.06, 0.41, 0.14, 0.47)):
            ant |= seg_dist(Xc, wy, sgn * ax, ay, sgn * bx, by) < 0.007
    mask = bm | hm | ant
    stripe = 0.5 + 0.5 * np.sin(wy * 120)
    col = lerp3([255, 190, 60], [190, 95, 10], np.clip((0.3 - wy) / 0.6, 0, 1))
    col = col * (0.75 + 0.25 * stripe)[..., None]
    return col, mask


def butterfly(t, tp, ox, oy, psi):
    Xc, Yc = GX - ox, GY - oy
    f = tp["f"]
    cR, cL = math.cos(f - psi), math.cos(f + psi)
    colR, mR, zR = wing_layer(t, Xc, Yc, cR, +1, 0.55 + 0.45 * abs(cR))
    colL, mL, zL = wing_layer(t, Xc, Yc, cL, -1, 0.55 + 0.45 * abs(cL))
    # nearer wing on top
    sR = zR * math.sin(f - psi)
    sL = zL * math.sin(f + psi)
    useR = mR & (~mL | (sR >= sL))
    col = np.where(useR[..., None], colR, colL)
    mask = mR | mL
    bcol, bmask = body_layer(t, Xc, Yc)
    col = np.where(bmask[..., None], bcol, col)
    mask = mask | bmask
    vis = mask & (N_FORM < tp["m"] * 1.15)
    return col, vis


def cloud_layer(t, tp, ox, oy):
    amt = tp["cloud"]
    r = np.hypot(GX - ox, GY - oy)
    env = np.exp(-(r / (0.22 + 0.16 * min(amt, 1.0))) ** 2)
    n = (0.6 * vnoise(GX * 6 + t * 0.4, GY * 6 - t * 0.3, 31)
         + 0.4 * vnoise(GX * 14 - t * 0.6, GY * 14 + t * 0.2, 32))
    dens = np.clip((n - 0.3) * 1.8, 0, 1) * env * min(amt, 1.0)
    spark = (N_HASH > 0.972) & (env > 0.15) & (amt > 0.05)
    spark &= (_hash(_cc * 1.0, _rr * 1.0 + np.floor(t * 8), 9.0) > 0.4)      # twinkle
    col = lerp3([5, 25, 120], [60, 190, 255], np.clip(dens * 1.5, 0, 1)) * (0.4 + dens[..., None])
    col = np.where(spark[..., None], np.array([220, 245, 255], np.float32), col)
    lum = np.where(spark, 1.0, dens)
    return col, lum


# ----------------------------------------------------------------------------
# Frame
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self):
        self.ox = self.oy = 0.0
        self.vx = self.vy = 0.0
        self.dxs = 0.0

    def update(self, dt, cx, cy, active):
        dx = float(np.clip((cx - W / 2) / (W / 2), -1, 1))
        dy = float(np.clip((cy - H / 2) / (H / 2), -1, 1))
        if not active:
            dx = dy = 0.0
        tx, ty = 0.22 * dx, 0.14 * dy
        for name, tgt in (("ox", tx), ("oy", ty)):
            pos, vel = getattr(self, name), getattr(self, "v" + name[1])
            vel += (30 * (tgt - pos) - 9 * vel) * dt
            setattr(self, "v" + name[1], vel)
            setattr(self, name, pos + vel * dt)
        self.dxs += (dx - self.dxs) * min(1, dt * 3)


def render_frame(t, cam, n_levels):
    tt = t % CYCLE
    tp = timeline(tt)
    bob = 0.025 * math.sin(t * 2.4) * tp["m"]
    ox, oy = cam.ox, cam.oy + bob
    psi = 0.35 * math.sin(t * 0.45) * tp["m"] + 0.45 * cam.dxs

    rgb = np.zeros((ROWS, COLS, 3), np.float32)
    lum = np.zeros((ROWS, COLS), np.float32)

    if tp["chrys"] > 0.01:
        c, v = chrysalis(t, tp, ox * 0.5, oy * 0.5)
        l = (c @ np.array([0.30, 0.59, 0.11], np.float32)) / 255
        rgb = np.where(v[..., None], c, rgb)
        lum = np.where(v, np.clip(l * 1.5, 0.08, 1), lum)

    if tp["m"] > 0.01:
        c, v = butterfly(t, tp, ox, oy, psi)
        l = (c @ np.array([0.30, 0.59, 0.11], np.float32)) / 255
        rgb = np.where(v[..., None], c, rgb)
        lum = np.where(v, np.clip(l * 1.5, 0.10, 1), lum)

    if tp["cloud"] > 0.02:
        c, l = cloud_layer(t, tp, ox, oy)
        take = l > lum
        rgb = np.where(take[..., None], c, rgb)
        lum = np.where(take, l, lum)

    lv = n_levels - 1
    idx = np.clip(np.floor(lum * lv + (BAYER - 0.5) * 0.9 + 0.5), 0, lv).astype(np.int32)
    idx[lum < 0.02] = 0
    return idx, rgb


def build_atlas():
    from PIL import Image, ImageDraw, ImageFont
    font = None
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf",
                 "cour.ttf", "Menlo.ttc", "Courier New.ttf"):
        try:
            font = ImageFont.truetype(name, GH - 1)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    gl = []
    for ch in dict.fromkeys(RAMP_CANDIDATES):
        im = Image.new("L", (GW, GH), 0)
        d = ImageDraw.Draw(im)
        try:
            d.text((GW / 2, GH / 2), ch, fill=255, font=font, anchor="mm")
        except Exception:
            d.text((0, 0), ch, fill=255, font=font)
        gl.append(np.asarray(im, np.float32) / 255.0)
    gl.sort(key=lambda g: g.sum())
    arr = np.stack(gl)
    return arr / max(arr.max(), 1e-6), len(arr)


def _box(a, k=2):
    for ax in (0, 1):
        a = sum(np.roll(a, d, axis=ax) for d in range(-k, k + 1)) / (2 * k + 1)
    return a


def compose(idx, rgb, atlas):
    col = np.clip(rgb * 1.6, 0, 255).astype(np.float32)
    g = atlas[idx]
    img = np.empty((ROWS, GH, COLS, GW, 3), np.float32)
    for ch in range(3):
        img[..., ch] = (g * col[:, :, ch, None, None]).transpose(0, 2, 1, 3)
    img = img.reshape(H, W, 3)

    glow = _box(_box(col, 2), 2)                                  # soft halo
    glow = np.repeat(np.repeat(glow, GH, axis=0), GW, axis=1)
    img = img + 0.55 * glow * np.array([0.5, 0.8, 1.0], np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
def main():
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("butterfly.py")
    clock = pygame.time.Clock()
    atlas, n_levels = build_atlas()
    cam = Camera()
    t0 = last = time.perf_counter()
    shot = 0
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                t0 = time.perf_counter()
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_s:
                pygame.image.save(screen, f"butterfly_{shot:03d}.png")
                shot += 1
        now = time.perf_counter()
        dt, last = min(now - last, 0.05), now
        t = now - t0
        cx, cy = pygame.mouse.get_pos()
        cam.update(dt, cx, cy, pygame.mouse.get_focused())
        idx, rgb = render_frame(t, cam, n_levels)
        pygame.surfarray.blit_array(screen, compose(idx, rgb, atlas).swapaxes(0, 1))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()
