"""GPU trainer for the Komi NNUE, (768 x king buckets -> H)x2 -> output buckets, SCReLU. File format: src/nnue.h.

    python tools/train_gpu.py <data dir> <out.bin> [--hidden 256] [--epochs 30] [--lam 0.7] [--scale 110] ...
    python tools/train_gpu.py <data dir> --check net.bin      # loss of an existing net on the held-out files

Reads every <data dir>/*.txt that kc-pack has packed to .bin. Whole files are held out for validation, so no game is
in both parts.
"""
import argparse
import struct
import time
from pathlib import Path

import numpy as np
import torch

QA, QB, SCALE = 255, 64, 400

# King bucket by the own king's square after mirroring (files a-d), from the first rank up. --king 1 = mirrored, one bucket.
KING = {1: ["0000"] * 8,
        4: ["0011", "2222"] + ["3333"] * 6,
        8: ["0123", "4455", "6666", "6666"] + ["7777"] * 4}


def king_map(k):
    return [int(row[f if f < 4 else 7 - f]) for row in KING[k] for f in range(8)] if k else [0] * 64


def load(files):
    a = np.concatenate([np.fromfile(f, np.uint8).reshape(-1, 36) for f in files])
    return torch.from_numpy(a)


def features(rec, mirror):
    """Packed records -> one-hot boards from the side to move's and the opponent's view, plus targets' raw parts."""
    nib = torch.stack((rec[:, :32] & 15, rec[:, :32] >> 4), 2).view(-1, 64).long()      # 0 empty, 1..12
    flags = rec[:, 35]
    if mirror:          # left-right mirroring is exact without castling rights
        m = ((flags & 2) == 0) & (torch.rand(len(rec), device=rec.device) < 0.5)
        nib = torch.where(m[:, None], nib.view(-1, 8, 8).flip(2).reshape(-1, 64), nib)
    black = (flags & 1).bool()
    one = torch.zeros(len(rec), 13, 64, device=rec.device)
    one.scatter_(1, nib[:, None], 1.0)
    white_view = one[:, 1:]
    black_view = torch.cat((white_view[:, 6:], white_view[:, :6]), 1).view(-1, 12, 8, 8).flip(2).reshape(-1, 12, 64)
    b = black[:, None, None]
    us, them = torch.where(b, black_view, white_view), torch.where(b, white_view, black_view)
    score = (rec[:, 32].int() | (rec[:, 33].int() << 8)).to(torch.int16).float()
    wdl = rec[:, 34].float() / 2
    count = (nib > 0).sum(1)
    return us.flatten(1), them.flatten(1), count, torch.where(black, -score, score), torch.where(black, 1 - wdl, wdl)


def flip_views(x):
    """Mirror left to right the views whose own king (plane 5) is on files e-h. Returns the views and king squares."""
    ksq = x[:, 5 * 64:6 * 64].argmax(1)
    flip = (ksq & 7) >= 4
    x = torch.where(flip[:, None], x.view(-1, 12, 8, 8).flip(3).reshape(-1, 768), x)
    return x, torch.where(flip, ksq ^ 7, ksq)


class Net(torch.nn.Module):
    """king = 0: one input set, no mirroring (old file format when out = 1). king >= 1: mirrored views, that many buckets."""
    def __init__(self, h, king=0, out=1):
        super().__init__()
        self.king, self.out = king, out
        self.w1 = torch.nn.Parameter(torch.randn(768, h) * (1 / 32) ** 0.5)
        self.wk = torch.nn.Parameter(torch.zeros(king, 768, h)) if king > 1 else None       # added to w1 per king bucket
        self.b1 = torch.nn.Parameter(torch.zeros(h))
        self.w2 = torch.nn.Parameter((torch.randn(2 * h) * (1 / h) ** 0.5).repeat(out, 1))
        self.b2 = torch.nn.Parameter(torch.zeros(out))
        self.register_buffer("map", torch.tensor(king_map(king)), persistent=False)

    def inputs(self):
        return self.w1[None] if self.wk is None else self.w1 + self.wk

    def forward(self, us, them, count, rounded=False):
        # rounded: compute with the int16 weights of the file, gradients go straight through the rounding
        w1, b1, w2 = (p + ((p * s).round() / s - p).detach() if rounded else p
                      for p, s in ((self.inputs(), QA), (self.b1, QA), (self.w2, QB)))
        x = torch.cat((us, them))
        if self.king:
            x, ksq = flip_views(x)
        if self.king > 1:
            order = self.map[ksq].argsort()
            sizes = torch.bincount(self.map[ksq], minlength=self.king).tolist()
            y = torch.cat([part @ w for part, w in zip(x[order].split(sizes), w1)])
            x = torch.empty_like(y).index_copy(0, order, y)
        else:
            x = x @ w1[0]
        a = torch.cat((x + b1).chunk(2), 1).clamp(0, 1)
        a = a * a
        if self.out == 1:
            return a @ w2[0] + self.b2[0]
        o = ((count - 2) * self.out // 32).clamp(0, self.out - 1)
        return (a @ w2.T + self.b2).gather(1, o[:, None])[:, 0]

    def save(self, path):
        parts = ((self.inputs(), QA), (self.b1, QA), (self.w2, QB), (self.b2, QA * QB))
        raw = [(p.detach() * s).round().clamp(-32767, 32767).cpu().numpy().astype("<i2").ravel() for p, s in parts]
        head = b""
        if self.king or self.out > 1:
            head = struct.pack("<4s4h64b", b"KCN2", self.b1.numel(), max(self.king, 1), self.out, self.king > 0, *king_map(self.king))
        Path(path).write_bytes(head + np.concatenate(raw).tobytes())

    @classmethod
    def read(cls, path):
        raw, king, out = Path(path).read_bytes(), 0, 1
        if raw[:4] == b"KCN2":
            h, king, out, mirror, *m = struct.unpack("<4h64b", raw[4:76])
            king = king if mirror else 0
            assert m == king_map(king), "unknown king buckets"
            raw = raw[76:]
        else:
            h = (len(raw) // 2 - 1) // 771
        k = max(king, 1)
        a = torch.from_numpy(np.frombuffer(raw, "<i2").astype(np.float32))
        n = cls(h, king, out)
        w1, b1, w2, b2 = a.split((k * 768 * h, h, out * 2 * h, out))
        with torch.no_grad():
            w1 = w1.view(k, 768, h) / QA
            if k > 1:
                n.w1.zero_(), n.wk.copy_(w1)
            else:
                n.w1.copy_(w1[0])
            n.b1.copy_(b1 / QA), n.w2.copy_(w2.view(out, -1) / QB), n.b2.copy_(b2 / (QA * QB))
        return n


def loss_of(net, rec, a, mirror=False, rounded=False):
    us, them, count, score, wdl = features(rec, mirror)
    target = a.lam * torch.sigmoid(score / a.scale) + (1 - a.lam) * wdl
    return ((torch.sigmoid(net(us, them, count, rounded) * SCALE / a.scale) - target) ** 2).mean()


@torch.no_grad()
def validate(net, val, a):
    return sum(loss_of(net, v, a).item() * len(v) for v in val.split(65536)) / len(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"), ap.add_argument("out", nargs="?"), ap.add_argument("--check")
    ap.add_argument("--hidden", type=int, default=256), ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lam", type=float, default=0.7), ap.add_argument("--scale", type=float, default=110.0)
    ap.add_argument("--batch", type=int, default=16384), ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1), ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--round-from", type=float, default=0.5, help="train with rounded weights after this part of the epochs")
    ap.add_argument("--from-seed", type=int, default=0, help="leave out training files with a smaller number")
    ap.add_argument("--val-from", type=int, default=0, help="leave out held-out files with a smaller number")
    ap.add_argument("--king", type=int, default=0, choices=[0, *KING], help="0 = old inputs, 1 = mirrored, more = king buckets")
    ap.add_argument("--out-buckets", type=int, default=1, help="output weights by the number of pieces")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    files = sorted(Path(a.data).glob("*.bin"))
    held = files[::a.val_every]
    val = load([f for f in held if int(f.stem) >= a.val_from]).cuda()
    if a.check:
        net = Net.read(a.check).cuda()
        print(f"{a.check}: hidden {net.b1.numel()} val {validate(net, val, a):.6f} on {len(val)} positions")
        return
    train = load([f for f in files if f not in held and int(f.stem) >= a.from_seed]).cuda()
    print(f"train {len(train)} val {len(val)} positions, hidden {a.hidden} king {a.king} out {a.out_buckets}", flush=True)
    net = Net(a.hidden, a.king, a.out_buckets).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, fused=True)
    steps = len(train) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.02,
                                                div_factor=10, final_div_factor=100)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm, tot = torch.randperm(len(train), device="cuda"), torch.zeros((), device="cuda")
        for i in range(steps):
            loss = loss_of(net, train[perm[i * a.batch:(i + 1) * a.batch]], a, mirror=True, rounded=ep > a.epochs * a.round_from)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                net.w2.clamp_(-1.98, 1.98)
            tot += loss.detach()
        print(f"epoch {ep} train {tot.item() / steps:.6f} val {validate(net, val, a):.6f} {time.time() - t0:.0f}s", flush=True)
    net.save(a.out)
    print(f"wrote {a.out}, quantised val {validate(Net.read(a.out).cuda(), val, a):.6f}")


if __name__ == "__main__":
    main()
