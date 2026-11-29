#!/usr/bin/env python3
"""ResNet-18 on CIFAR-10 / CIFAR-100 with RMSprop (= Adam with beta1 = 0) or SGD.

Follows the official code (github.com/soundsinteresting/RMSprop, cifar_resnet.py):
  * torchvision ResNet-18, ImageNet stem (7x7 stride-2 conv + maxpool) on 32x32 input
  * Adam(lr=1e-3, betas=(0, beta2), eps=1e-8, weight_decay=0)
  * lr = lr0 / sqrt(1 + epoch), set at the END of each epoch
    -> epoch e (0-indexed) trains with lr0 for e = 0, lr0 / sqrt(e) for e >= 1
  * ToTensor + Normalize(0.5, 0.5); no augmentation, no weight decay, no clipping
  * the official script calls net.eval() right after building the net, so BatchNorm
    runs on its (never-updated) running stats during training. --bn eval copies that;
    --bn train is normal BatchNorm. CHECK THIS IN THE OFFICIAL FILE BEFORE THE FREEZE.
  * the official net comes from torch.hub resnet18 with the default 1000-way head;
    --head official1000 keeps that, --head classes uses 10/100 outputs.

Speed changes that don't change the maths:
  * the whole dataset lives on the GPU as uint8; batches are indexed directly
    (no DataLoader), normalised on the fly
  * no per-step .item(); NaN is checked every 200 steps and the run stops on NaN
  * optional "dead" stop: train acc at chance for K epochs in a row
  * checkpoint every epoch, resume after a Colab disconnect

fp32 only: no AMP (GradScaler skips NaN steps and would hide divergence), TF32 off.

Example:
  python src/train.py --dataset cifar10 --opt rmsprop --bs 32 --beta2 0.9 --epochs 20 --seed 0
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CHANCE, NUM_CLASSES, is_done, read_rows, run_name  # noqa: E402

import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402
import torchvision                # noqa: E402


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--opt", choices=["rmsprop", "sgd"], default="rmsprop")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--momentum", type=float, default=0.9, help="SGD only")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bn", choices=["eval", "train"], default="eval",
                   help="eval = official code (net.eval() before training)")
    p.add_argument("--head", choices=["official1000", "classes"], default="official1000")
    p.add_argument("--stop-dead", type=int, default=0,
                   help="stop if train acc <= chance+1 for this many epochs in a row (0 = never)")
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="", help="checkpoint folder ('' = no checkpoints)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--max-steps", type=int, default=0, help="smoke test: stop each epoch after N steps")
    p.add_argument("--download-only", action="store_true")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(dataset, root, train):
    cls = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.CIFAR100
    ds = cls(root=root, train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()     # uint8, N x 3 x 32 x 32
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def normalize(x_uint8):
    # == ToTensor() then Normalize((0.5,)*3, (0.5,)*3)
    return x_uint8.float().div_(255.0).sub_(0.5).div_(0.5)


@torch.no_grad()
def evaluate(model, X, Y, bn_mode, bs=1000):
    was_training = model.training
    if bn_mode == "train":
        model.eval()
    correct = torch.zeros((), device=X.device, dtype=torch.long)
    for s in range(0, len(X), bs):
        out = model(normalize(X[s:s + bs]))
        correct += (out.argmax(1) == Y[s:s + bs]).sum()
    model.train(was_training)
    return 100.0 * correct.item() / len(X)


def total_grad_norm(params):
    grads = [p.grad for p in params if p.grad is not None]
    try:
        norms = torch._foreach_norm(grads)
    except Exception:                                   # older torch / odd backend
        norms = [g.norm() for g in grads]
    return torch.linalg.vector_norm(torch.stack(norms))


def main():
    a = get_args()
    if a.opt == "sgd":
        a.beta2 = 0.0
    if a.download_only:
        load_split(a.dataset, a.data_root, True)
        load_split(a.dataset, a.data_root, False)
        print("downloaded", a.dataset)
        return

    name = run_name(a.dataset, a.opt, a.bs, a.beta2, a.seed)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, name + ".jsonl")
    ckpt_path = os.path.join(a.ckpt_dir, name + ".pt") if a.ckpt_dir else ""

    rows = read_rows(log_path)
    if is_done(rows, a.epochs):
        print(f"[skip] {name} already finished ({len(rows)} epochs)")
        return

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    dev = pick_device(a.device)
    torch.manual_seed(a.seed)

    Xtr, Ytr = load_split(a.dataset, a.data_root, True)
    Xte, Yte = load_split(a.dataset, a.data_root, False)
    Xtr, Ytr, Xte, Yte = Xtr.to(dev), Ytr.to(dev), Xte.to(dev), Yte.to(dev)
    N = len(Xtr)

    n_out = 1000 if a.head == "official1000" else NUM_CLASSES[a.dataset]
    model = torchvision.models.resnet18(weights=None, num_classes=n_out).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if a.opt == "rmsprop":
        opt = torch.optim.Adam(params, lr=a.lr, betas=(0.0, a.beta2), eps=1e-8, weight_decay=0)
    else:
        opt = torch.optim.SGD(params, lr=a.lr, momentum=a.momentum)

    start_epoch, dead_count = 0, 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)   # our own file
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, dead_count = ck["epoch"], ck.get("dead_count", 0)
        rows = rows[:start_epoch]
        print(f"[resume] {name} from epoch {start_epoch}")
    else:
        rows = []
    with open(log_path, "w") as f:                       # rewrite only the epochs we trust
        for r in rows:
            f.write(json.dumps(r) + "\n")

    chance = CHANCE[a.dataset]
    print(f"[start] {name} on {dev}, {math.ceil(N / a.bs)} steps/epoch, bn={a.bn}, head={a.head}")

    for epoch in range(start_epoch, a.epochs):
        lr = a.lr if epoch == 0 else a.lr / math.sqrt(epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train(a.bn == "train")                     # bn=eval -> model.eval(), like the official code

        t0 = time.time()
        gen = torch.Generator().manual_seed(a.seed * 100003 + epoch)
        perm = torch.randperm(N, generator=gen).to(dev)
        loss_sum = torch.zeros((), device=dev)
        gn_sum = torch.zeros((), device=dev)
        steps, nan = 0, False
        for s in range(0, N, a.bs):
            idx = perm[s:s + a.bs]
            out = model(normalize(Xtr[idx]))
            loss = F.cross_entropy(out, Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn_sum += total_grad_norm(params)
            opt.step()
            loss_sum += loss.detach()
            steps += 1
            if steps % 200 == 0 and not torch.isfinite(loss_sum).item():
                nan = True
                break
            if a.max_steps and steps >= a.max_steps:
                break
        if not torch.isfinite(loss_sum).item():
            nan = True

        if nan:
            tr_acc = te_acc = float("nan")
        else:
            tr_acc = evaluate(model, Xtr, Ytr, a.bn)
            te_acc = evaluate(model, Xte, Yte, a.bn)
        dead_count = dead_count + 1 if (not nan and tr_acc <= chance + 1.0) else 0
        stop = "nan" if nan else ("dead" if a.stop_dead and dead_count >= a.stop_dead else None)

        row = {
            "dataset": a.dataset, "opt": a.opt, "bs": a.bs, "beta2": a.beta2, "seed": a.seed,
            "epoch": epoch + 1, "lr": lr, "steps": steps,
            "train_loss": (loss_sum / steps).item() if steps else float("nan"),
            "train_acc": tr_acc, "test_acc": te_acc,
            "grad_norm": (gn_sum / steps).item() if steps else float("nan"),
            "nan": nan, "stop": stop, "bn": a.bn, "head": a.head,
            "wall_s": round(time.time() - t0, 2),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        print(f"[{name}] ep {epoch + 1:3d} lr {lr:.2e} loss {row['train_loss']:.4f} "
              f"train {tr_acc:6.2f} test {te_acc:6.2f} |g| {row['grad_norm']:.3g} "
              f"{row['wall_s']:.0f}s" + (f"  STOP={stop}" if stop else ""), flush=True)

        if stop:
            break
        if ckpt_path:
            os.makedirs(a.ckpt_dir, exist_ok=True)
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch + 1, "dead_count": dead_count}, tmp)
            os.replace(tmp, ckpt_path)

    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)                             # finished: free Drive space
    print(f"[done] {name}")


if __name__ == "__main__":
    main()
