"""Retrains the network of the browser (same 108,044 weights) so that it copes with recordings it has never heard.

    python train.py mels.npz out [--minutes 6] [--hold 0..4]

--hold F keeps one fifth of the *recordings* of every instrument out of the training, to measure honestly.
"""
import argparse, json, re, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ORDER = ["Bandola", "Charango", "Guitarra", "Requinto", "Bombo", "Cajon", "Chajchas", "Guacharaca", "Ocarina", "Quena", "Toyo", "Zampoña"]
FRAMES, MELS = 128, 128
VARIANT = r"(?:-\d*)?-?(?:noise|speed_up|slow_down|pitch_up|pitch_down|shift)"

def source(stem):
    """The clip a file was made from: 'Charango-09-5-pitch_down' -> 'Charango-09'."""
    while (m := re.search(VARIANT + r"$", stem)): stem = stem[:m.start()]
    return stem

def number(s):
    m = re.search(r"(\d+)\)?$", s); return int(m[1]) if m else 0

class Net(nn.Module):
    """Exactly the layers of src/recognizer/network.js."""
    def __init__(s):
        super().__init__()
        s.c = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in ((1, 32), (32, 64), (64, 128)))
        s.n = nn.ModuleList(nn.BatchNorm2d(b, eps=1e-3, momentum=0.05) for b in (32, 64, 128))
        s.m, s.a, s.b = nn.Linear(20, 64), nn.Linear(192, 64), nn.Linear(64, 12)
        s.drop = nn.Dropout(0.3)
    def forward(s, image, coefficients):
        x = F.max_pool2d(s.n[0](F.relu(s.c[0](image[:, None]))), 2)
        x = F.max_pool2d(s.n[1](F.relu(s.c[1](x))), 2)
        x = s.n[2](F.relu(s.c[2](x))).mean((2, 3))
        x = torch.cat([x, F.relu(s.m(coefficients))], 1)
        return s.b(s.drop(F.relu(s.a(s.drop(x)))))

DCT = torch.tensor(np.stack([np.sqrt((2 if k else 1) / MELS) * np.cos(np.pi * k * (2 * np.arange(MELS) + 1) / (2 * MELS)) for k in range(20)]), dtype=torch.float32)

def features(power):
    """Mel power [clips, 128, frames] -> what the network sees. Relative to the loudest point, so the volume does not matter."""
    db = 10 * torch.log10(power.clamp_min(1e-10))
    db = (db - db.amax((1, 2), keepdim=True)).clamp_min(-80)
    return db / 80 + 1, db.mean(2) @ DCT.T / 50

def augment(p, g):
    """Another room, another microphone, another player: new versions of the same clips in every step."""
    n, m, t = p.shape; r = lambda *s: torch.rand(*s, generator=g)
    out = torch.empty(n, m, t)
    for i in range(n):  # pitch and speed
        k, s = 2 ** ((r(1).item() - .5) * .5), 0.8 + .45 * r(1).item()
        # Bands above 1 kHz (band 34) are spaced by a fixed ratio; below they are linear. Move the axis accordingly.
        hz = MEL_HZ / k
        band = torch.where(hz < 1000, hz * 3 / 200, 15 + torch.log(hz.clamp_min(1) / 1000) / 0.0687517) / TOP * (m + 1) - 1
        y = (band.clamp(0, m - 1) / (m - 1) * 2 - 1)
        x = ((torch.arange(t) * s) % t) / (t - 1) * 2 - 1
        out[i] = F.grid_sample(p[i][None, None], torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], -1)[None], align_corners=True, padding_mode="border")[0, 0]
    p = out
    a = torch.arange(m)[None, :, None] / m
    curve = sum((r(n, 1, 1) * 2 - 1) * w * torch.cos(np.pi * f * a + 6.28 * r(n, 1, 1)) for f, w in ((.5, 9), (1, 7), (2, 5), (4, 3), (7, 2)))
    p = p * 10 ** (curve / 10)
    low, high = r(n, 1, 1) * .12 * (r(n, 1, 1) < .4), 1 - r(n, 1, 1) * .4 * (r(n, 1, 1) < .4)
    p = p * 10 ** (-(torch.relu(low - a) + torch.relu(a - high)) * 25)
    if r(1) < .5:  # an echo that dies away
        d = (r(n, 1) * .75)
        q = [p[:, :, 0]]
        for f in range(1, t): q.append(p[:, :, f] + d * q[-1])
        p = torch.stack(q, 2)
    loud = p.amax((1, 2), keepdim=True)
    tilt = 10 ** (-(r(n, 1, 1) * 3) * a)
    p = p + loud * 10 ** (-(1.5 + 5.5 * r(n, 1, 1))) * tilt * -torch.log(r(n, m, t).clamp_min(1e-6)) * (r(n, 1, 1) < .7)
    for axis, most in ((1, 18), (2, t // 5)):
        size = p.shape[axis]
        w, at = (r(n, 1) * most), r(n, 1) * size
        k = torch.arange(size)[None]
        hide = (k >= at) & (k < at + w)
        p = p.masked_fill(hide[:, :, None] if axis == 1 else hide[:, None, :], 0)
    return p

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mels"); ap.add_argument("out"); ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--hold", type=int, default=-1); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--plain", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    o = ap.parse_args(); torch.set_num_threads(o.threads); torch.manual_seed(o.seed); np.random.seed(o.seed); g = torch.Generator().manual_seed(o.seed)
    Z = np.load(o.mels); data = 10.0 ** Z["data"].astype(np.float32); ends = np.cumsum(Z["lengths"]); starts = ends - Z["lengths"]
    names = [n.split("/", 1) for n in Z["names"]]
    # The folder Cajon has 70 files called Bombo: doubtful label, so they are left out.
    good = np.array([not (c == "Cajon" and s.startswith("Bombo")) for c, s in names])
    y = np.array([ORDER.index(c) for c, _ in names]); src = [f"{c}/{source(s)}" for c, s in names]
    fold = np.zeros(len(names), int)
    for c in ORDER:
        u = sorted({s for s in src if s.startswith(c + "/")}, key=lambda s: (re.sub(r"\d+\)?$", "", s), number(s)))
        where = {s: min(4, k * 5 // len(u)) for k, s in enumerate(u)}
        for i, s in enumerate(src):
            if s in where: fold[i] = where[s]
    train = np.flatnonzero(good & (fold != o.hold)); test = np.flatnonzero(good & (fold == o.hold))
    print(len(train), "clips to learn,", len(test), "to test;", len({src[i] for i in train}), "different fragments", flush=True)
    hz = lambda k: k * 200 / 3 if k < 15 else 1000 * np.exp(0.0687517 * (k - 15))
    TOP = 15 + np.log(8) / 0.0687517
    MEL_HZ = torch.tensor([hz(TOP * (i + 1) / (MELS + 1)) for i in range(MELS)], dtype=torch.float32)

    def cut(i, frames, rng=None):
        """A stretch of the clip; a short one starts again, so its length gives nothing away."""
        p = data[starts[i]:ends[i]]; n = len(p); at = rng.integers(max(1, n - frames + 1)) if rng else 0
        return p[(at + np.arange(frames)) % n].T
    by = [[i for i in train if y[i] == c] for c in range(12)]
    groups = [list({src[i]: 0 for i in b}) for b in by]; of = {}
    for i in train: of.setdefault(src[i], []).append(i)
    rng = np.random.default_rng(o.seed)
    net = Net().to(memory_format=torch.channels_last); B = 48
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); mean = {k: v.clone().float() for k, v in net.state_dict().items()}
    def check(model):
        model.eval(); hit = np.zeros((12, 2))
        with torch.no_grad():
            for k in range(0, len(test), 64):
                b = test[k:k + 64]; q = model(*features(torch.tensor(np.stack([cut(i, FRAMES) for i in b])))).argmax(1).numpy()
                for i, a in zip(b, q): hit[y[i]] += (a == y[i], 1)
        model.train(); return hit
    began, step = time.time(), 0
    while (now := (time.time() - began) / 60 / o.minutes) < 1:
        for q in opt.param_groups: q["lr"] = 2.5e-3 * min(1, step / 100) * (0.5 + 0.5 * np.cos(np.pi * now)) + 1e-6
        c = rng.integers(12, size=B); pick = [rng.choice(of[groups[k][rng.integers(len(groups[k]))]]) for k in c]
        p = torch.tensor(np.stack([cut(i, 64, rng) for i in pick])); t = F.one_hot(torch.tensor(c), 12).float()
        if not o.plain:
            p = augment(p, g)
            if rng.random() < .3:  # two instruments at once: say both
                w = rng.permutation(B); k = float(rng.uniform(.0, .35)); s = p.amax((1, 2), keepdim=True); p = p / s * (1 - k) + (p / s)[w] * k; t = t * (1 - k) + t[w] * k
        image, co = features(p)
        loss = F.cross_entropy(net(image.contiguous(), co), t, label_smoothing=.05)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step(); step += 1
        k = min(.995, (step + 1) / (step + 10))
        for a, v in net.state_dict().items(): mean[a].mul_(k).add_(v.float(), alpha=1 - k)
        if step % 100 == 0: print(f"{step} {time.time() - began:4.0f}s {loss.item():.3f}", flush=True)
    final = Net(); final.load_state_dict({k: v.long() if "tracked" in k else v for k, v in mean.items()})
    torch.save(final.state_dict(), o.out + ".pt")
    if len(test):
        h = check(final); print("recordings never heard:", f"{h[:, 0].sum() / h[:, 1].sum():.3f}", "per instrument", dict(zip(ORDER, (h[:, 0] / h[:, 1]).round(2))), "mean", (h[:, 0] / h[:, 1]).mean().round(3), flush=True)
