#!/usr/bin/env python3
"""
Section-4 (Leiber et al. 2022, Eq. 8) learnable-STFT training, improved recipe.

This file sits NEXT TO your existing
    train_vantassel_spectrogram_2dcnn_learnable_stft_section4_optimize_ssim.py
and re-uses everything from it (dataset, preprocessing, PSD/SNR noise, SSIM,
plots, branch permutation, real-field inference). It replaces only:

  1. The STFT module (fixes + stabilizes Section 4):
       - alpha, theta_initial, theta_min, N are CLI parameters (were hard-coded).
       - Hann window is centered inside the N-support with offset (N-theta)/2 so
         that theta=N reproduces SciPy's periodic Hann exactly (matches your
         fixed-window baseline at the starting point).
       - Frame i starts at b_i=floor(i*alpha*theta); the window is shifted by
         frac(i*alpha*theta) (the differentiable part of Eq. 8). The Fourier
         phase factor of Eq. 8 has unit modulus and disappears under abs(),
         so it is omitted.
       - Frame count varies with theta (paper, Sec. 4). The spectrogram is then
         resampled in time to a FIXED number of frames, so the CNN always sees
         the same geometry and cuDNN does not re-tune on every shape.
       - Safe magnitude sqrt(re^2+im^2+eps) (no NaN grads on all-zero frames).
  2. Loss: (1 - SSIM) + lambda_mae * MAE/1000 from epoch 1. No MAE warm-up
     needed, and the luminance blind spot of SSIM is covered.
  3. Optimisation: theta frozen for a few epochs, then trained with its own lr
     and its own (slow) cosine schedule; CNN gets warm-up + cosine; EMA of all
     weights (used for validation / checkpointing / test); grad clipping;
     optional warm start from a fixed-theta checkpoint; time-budget guard so
     the test evaluation always runs inside the SLURM wall time.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_vantassel_spectrogram_2dcnn_learnable_stft_section4_optimize_ssim as base  # noqa: E402


# ============================================================
# Extra CLI arguments (stripped from argv before base.parse_args)
# ============================================================

def parse_extra():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--alpha", type=float, default=0.125,
                   help="Fixed hop/theta ratio. 0.125 -> hop 32 at theta=256 (same as the fixed baseline).")
    p.add_argument("--theta_initial", type=float, default=256.0)
    p.add_argument("--theta_min", type=float, default=64.0,
                   help="Lower bound for theta (limits the number of frames).")
    p.add_argument("--theta_lr", type=float, default=2e-3)
    p.add_argument("--theta_freeze_epochs", type=int, default=3,
                   help="Epochs with theta frozen so the CNN adapts first.")
    p.add_argument("--fixed_frames", type=int, default=24,
                   help="Resample STFT time axis to this many frames (0 = keep variable, as in the paper).")
    p.add_argument("--lambda_mae", type=float, default=0.5)
    p.add_argument("--ema_decay", type=float, default=0.998, help="0 disables EMA.")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--min_lr_frac", type=float, default=0.02)
    p.add_argument("--theta_min_lr_frac", type=float, default=0.2)
    p.add_argument("--init_checkpoint", type=str, default="",
                   help="Optional fixed-theta baseline checkpoint to warm-start CNN weights.")
    p.add_argument("--time_budget_minutes", type=float, default=0.0,
                   help="Stop training gracefully after this many minutes (0 = no limit).")
    extra, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return extra


# ============================================================
# Differentiable fixed-overlap STFT (Section 4, Eq. 8)
# ============================================================

class DiffFixedOverlapSTFT(nn.Module):
    def __init__(self, *, n_support, alpha, fs, freq_min, freq_max, log_scale,
                 normalize, theta_initial, theta_min, fixed_frames):
        super().__init__()
        N = int(n_support)
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0,1]")
        if not (theta_min < theta_initial < N):
            raise ValueError(f"Need theta_min < theta_initial < N, got {theta_min}, {theta_initial}, {N}")
        self.n_support = N
        self.alpha = float(alpha)
        self.fs = float(fs)
        self.log_scale = float(log_scale)
        self.normalize = bool(normalize)
        self.theta_min = float(theta_min)
        self.fixed_frames = int(fixed_frames)

        q = (theta_initial - theta_min) / (N - theta_min)
        self.theta_raw = nn.Parameter(torch.tensor(math.log(q / (1.0 - q)), dtype=torch.float32))

        self.register_buffer("sample_indices", torch.arange(N, dtype=torch.float32))
        freqs = torch.fft.rfftfreq(N, d=1.0 / self.fs)
        mask = torch.ones_like(freqs, dtype=torch.bool)
        if freq_min is not None:
            mask &= freqs >= float(freq_min)
        if freq_max is not None:
            mask &= freqs <= float(freq_max)
        sel = torch.nonzero(mask, as_tuple=True)[0]
        if sel.numel() == 0:
            raise ValueError("No STFT frequencies selected")
        self.register_buffer("frequency_bin_indices", sel)
        self.register_buffer("frequency_hz", freqs[sel])

    @property
    def n_freq(self):
        return int(self.frequency_bin_indices.numel())

    def theta_samples(self):
        return self.theta_min + (self.n_support - self.theta_min) * torch.sigmoid(self.theta_raw)

    def effective_hop_samples(self):
        return self.alpha * self.theta_samples()

    def _raw_frames(self, T, theta):
        # frame i is centred at original time i*alpha*theta; keep all frames whose
        # Hann support (half-width theta/2) still touches the record [0, T).
        return max(1, int(math.ceil((T + 0.5 * theta) / (self.alpha * theta))))

    def n_frames_for_length(self, T):
        if self.fixed_frames > 0:
            return self.fixed_frames
        return self._raw_frames(T, float(self.theta_samples().detach().cpu()))

    def forward(self, waveform):
        if waveform.ndim != 3:
            raise ValueError(f"Expected (B,R,T), got {tuple(waveform.shape)}")
        waveform = waveform.float()
        B, R, T = waveform.shape
        N = self.n_support
        theta = self.theta_samples()
        n_frames = self._raw_frames(T, float(theta.detach()))
        k = self.sample_indices

        i = torch.arange(n_frames, device=waveform.device, dtype=torch.float32)
        pos = i * self.alpha * theta
        b_float = torch.floor(pos).detach()
        frac = pos - b_float                      # d(frac)/d(theta) = i*alpha
        b_int = b_float.long()

        # Centered continuous Hann (Eq. 4) with per-frame fractional shift (Eq. 8).
        u = k[None, :] - frac[:, None] - 0.5 * (N - theta)
        inside = (u >= 0.0) & (u <= theta)
        window = torch.where(
            inside,
            0.5 - 0.5 * torch.cos(2.0 * math.pi * u / theta),
            torch.zeros_like(u),
        )
        window = window / window.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        left = N // 2
        right = 2 * N
        padded = F.pad(waveform, (left, right))
        idx = b_int[:, None] + k.long()[None, :]
        if int(idx.max()) >= padded.shape[-1]:
            raise RuntimeError("Insufficient right padding for Section-4 frames")
        frames = padded[..., idx]                 # (B,R,n_frames,N)

        z = torch.fft.rfft(frames * window[None, None], n=N, dim=-1)
        z = z.index_select(-1, self.frequency_bin_indices)
        mag = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-12)
        spec = mag.transpose(-2, -1)              # (B,R,F,n_frames)
        if self.log_scale > 0:
            spec = torch.log1p(self.log_scale * spec)
        if self.normalize:
            spec = spec / (spec.amax(dim=(1, 2, 3), keepdim=True) + 1e-12)

        if self.fixed_frames > 0 and n_frames != self.fixed_frames:
            Fq = spec.shape[2]
            if n_frames > self.fixed_frames:
                spec = F.adaptive_avg_pool2d(spec, (Fq, self.fixed_frames))
            else:
                spec = F.interpolate(spec, size=(Fq, self.fixed_frames),
                                     mode="bilinear", align_corners=False)
        return spec


# ============================================================
# Helpers: loss, EMA, schedules
# ============================================================

def objective(pred, y, lam):
    ssim = base.ssim_per_image_torch(y, pred, detach_pred=False).mean()
    mae = (pred - y).abs().mean()
    loss = (1.0 - ssim) + lam * mae / 1000.0
    return loss, ssim.detach(), mae.detach()


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.n = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1.0 - d)
            else:
                e.copy_(m)


def cosine_factor(e, total, warm, min_frac):
    if warm > 0 and e < warm:
        return (e + 1) / warm
    prog = (e - warm) / max(1, total - warm)
    prog = min(max(prog, 0.0), 1.0)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


def train_epoch(model, ema, loader, optimizer, device, epoch, args, extra, theta_frozen):
    model.train()
    theta_param = model.learnable_stft.theta_raw
    tot = {"loss": 0.0, "ssim": 0.0, "mae": 0.0}
    n_samples = 0
    g_sum, g_abs, g_cnt = 0.0, 0.0, 0
    t0 = time.time()

    for bi, (x, y) in enumerate(loader, start=1):
        x = tuple(xi.to(device, non_blocking=True) for xi in x)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred = model(*x)
        loss, ssim, mae = objective(pred, y, extra.lambda_mae)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {bi}")
        loss.backward()

        if theta_param.grad is not None:
            gv = float(theta_param.grad)
            g_sum += gv
            g_abs += abs(gv)
            g_cnt += 1
        if theta_frozen:
            theta_param.grad = None
        if extra.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), extra.grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)

        bs = y.shape[0]
        n_samples += bs
        tot["loss"] += float(loss.detach()) * bs
        tot["ssim"] += float(ssim) * bs
        tot["mae"] += float(mae) * bs

        if args.print_every > 0 and (bi % args.print_every == 0 or bi == len(loader)):
            print(f"  epoch {epoch:03d} | batch {bi:05d}/{len(loader):05d} | "
                  f"loss={tot['loss']/n_samples:.5f} | SSIM={tot['ssim']/n_samples:.5f} | "
                  f"MAE={tot['mae']/n_samples:.2f} m/s | "
                  f"samples/s={n_samples/max(time.time()-t0,1e-9):.1f}", flush=True)

    return {
        "loss": tot["loss"] / n_samples,
        "ssim": tot["ssim"] / n_samples,
        "mae_mps": tot["mae"] / n_samples,
        "theta_grad_mean": g_sum / max(g_cnt, 1),
        "theta_grad_abs_mean": g_abs / max(g_cnt, 1),
    }


# ============================================================
# Main
# ============================================================

def main():
    extra = parse_extra()
    args = base.parse_args()
    base.set_seed(args.seed, deterministic=args.deterministic)
    t_start = time.time()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augment = bool(args.augment and not args.no_augment)
    dc_correction = not args.no_dc_correction
    fft_size_eq_time = bool(args.fft_size_eq_time)
    use_psd = bool(args.psd_snr_noise)
    enable_jitter = (not args.no_jitter) and not use_psd

    psd_cfg = None
    if use_psd:
        dists = args.receiver_distances_m if len(args.receiver_distances_m) > 0 else base.default_receiver_distances_m()
        psd_cfg = base.build_psd_snr_noise_config(
            psd_csv=args.psd_csv, snr_csv=args.snr_csv, receiver_distances_m=dists,
            expected_receivers=24, expected_time=args.expected_time, fs=args.spec_fs,
            snr_definition=args.snr_definition, psd_outside=args.psd_outside,
            noise_multiplier=args.noise_multiplier)

    preprocess_kwargs = {
        "dc_correction": dc_correction, "cosine_taper_ms": args.cosine_taper_ms,
        "filter_low": args.filter_low, "filter_high": args.filter_high,
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "fft_size_eq_time": fft_size_eq_time,
    }
    spec_normalize = not args.no_spec_normalize
    use_branch_gates = bool(args.use_branch_gates and not args.no_branch_gates)
    use_aux_heads = bool(args.use_aux_heads and not args.no_aux_heads)
    run_perm = bool(args.run_branch_permutation and not args.no_branch_permutation)

    spec_dataset_kwargs = {
        "spec_fs": args.spec_fs, "spec_nperseg": args.spec_nperseg,
        "spec_noverlap": args.spec_noverlap, "spec_nfft": args.spec_nfft,
        "spec_freq_min": args.spec_freq_min, "spec_freq_max": args.spec_freq_max,
        "spec_log_scale": args.spec_log_scale, "spec_normalize": spec_normalize,
        "spec_source": args.spec_source, "spec_filter_low": args.spec_filter_low,
        "spec_filter_high": args.spec_filter_high,
    }
    spec_preprocess_kwargs = {
        "spec_source": args.spec_source, "dc_correction": dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms, "filter_low": args.filter_low,
        "filter_high": args.filter_high, "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "spec_filter_low": args.spec_filter_low, "spec_filter_high": args.spec_filter_high,
    }
    spec_function_kwargs = {
        "fs": args.spec_fs, "nperseg": args.spec_nfft, "noverlap": 0, "nfft": args.spec_nfft,
        "freq_min": args.spec_freq_min, "freq_max": args.spec_freq_max,
        "log_scale": args.spec_log_scale, "normalize": spec_normalize,
    }

    N = int(args.spec_nfft)
    stft = DiffFixedOverlapSTFT(
        n_support=N, alpha=extra.alpha, fs=args.spec_fs,
        freq_min=args.spec_freq_min, freq_max=args.spec_freq_max,
        log_scale=args.spec_log_scale, normalize=spec_normalize,
        theta_initial=extra.theta_initial, theta_min=extra.theta_min,
        fixed_frames=extra.fixed_frames)
    n_spec_freq = stft.n_freq
    n_spec_frames = extra.fixed_frames if extra.fixed_frames > 0 else stft._raw_frames(args.expected_time, extra.theta_initial)

    print("=" * 70)
    print("VB2025 + Section-4 learnable STFT (improved recipe)")
    print(f"N={N} alpha={extra.alpha} theta0={extra.theta_initial} theta_min={extra.theta_min}")
    print(f"freq bins={n_spec_freq} | fixed_frames={extra.fixed_frames} | "
          f"hop0={extra.alpha*extra.theta_initial:.1f} samples")
    print(f"loss = (1-SSIM) + {extra.lambda_mae} * MAE/1000 | EMA={extra.ema_decay} | "
          f"theta frozen {extra.theta_freeze_epochs} ep | theta_lr={extra.theta_lr}")
    print("=" * 70, flush=True)

    train_files = base.discover_hdf5_files(args.train_dir)
    val_files = base.discover_hdf5_files(args.val_dir)
    test_files = base.discover_hdf5_files(args.test_dir)

    train_ds = base.FWIDataset(
        train_files, expected_time=args.expected_time, training=True, augment=augment,
        base_seed=args.seed, **preprocess_kwargs, **spec_dataset_kwargs,
        p_flip=args.p_flip, p_negate=args.p_negate, max_time_shift_ms=args.max_time_shift_ms,
        enable_jitter=enable_jitter, psd_snr_noise_config=psd_cfg)
    val_ds = base.FWIDataset(val_files, expected_time=args.expected_time, training=False,
                             augment=False, base_seed=args.seed, **preprocess_kwargs, **spec_dataset_kwargs)
    test_ds = base.FWIDataset(test_files, expected_time=args.expected_time, training=False,
                              augment=False, base_seed=args.seed, **preprocess_kwargs, **spec_dataset_kwargs)
    print(f"Train/Val/Test samples: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}", flush=True)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    common = {"num_workers": args.num_workers, "pin_memory": torch.cuda.is_available(),
              "drop_last": False, "worker_init_fn": base.seed_worker}
    if args.num_workers > 0:
        common.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen, **common)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **common)

    # Build base model (its own STFT is a placeholder) and swap in ours.
    model = base.VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_n_freq=n_spec_freq, spec_n_frames=n_spec_frames, spec_fs=args.spec_fs,
        spec_nperseg=N, spec_noverlap=N - 32, spec_nfft=N,
        spec_freq_min=args.spec_freq_min, spec_freq_max=args.spec_freq_max,
        spec_log_scale=args.spec_log_scale, spec_normalize=spec_normalize,
        use_branch_gates=use_branch_gates, use_aux_heads=use_aux_heads)
    model.learnable_stft = stft
    model.to(device)

    if extra.init_checkpoint:
        ck = torch.load(extra.init_checkpoint, map_location="cpu")
        sd = {k: v for k, v in ck["model_state_dict"].items() if not k.startswith("learnable_stft")}
        res = model.load_state_dict(sd, strict=False)
        print(f"Warm-started from {extra.init_checkpoint}")
        print(f"  missing keys   : {res.missing_keys}")
        print(f"  unexpected keys: {res.unexpected_keys}", flush=True)

    criterion = nn.L1Loss()
    theta_param = model.learnable_stft.theta_raw
    optimizer = torch.optim.Adam(
        [{"params": [p for p in model.parameters() if p is not theta_param], "lr": args.lr},
         {"params": [theta_param], "lr": extra.theta_lr}],
        weight_decay=args.weight_decay, eps=args.adam_eps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[
        lambda e: cosine_factor(e, args.epochs, extra.warmup_epochs, extra.min_lr_frac),
        lambda e: cosine_factor(e, args.epochs, 0, extra.theta_min_lr_frac),
    ])
    ema = EMA(model, extra.ema_decay) if extra.ema_decay > 0 else None
    eval_model = ema.module if ema is not None else model

    config = vars(args).copy()
    config.update({"extra": vars(extra), "device": str(device),
                   "train_files": train_files, "val_files": val_files, "test_files": test_files})
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    hist = output_dir / "history.csv"
    with open(hist, "w") as f:
        f.write("epoch,train_mae_mps,train_ssim,val_mae_mps,val_ssim,"
                "cnn_lr,theta_lr,theta_samples,theta_live,hop_samples,"
                "theta_grad_mean,theta_grad_abs_mean,train_loss\n")

    best_ssim, best_mae, best_epoch = -math.inf, math.inf, -1
    last_epoch_time = 0.0

    for epoch in range(1, args.epochs + 1):
        if extra.time_budget_minutes > 0:
            elapsed_min = (time.time() - t_start) / 60.0
            if elapsed_min + last_epoch_time / 60.0 > extra.time_budget_minutes:
                print(f"Time budget reached ({elapsed_min:.1f} min). Stopping training early.", flush=True)
                break
        t0 = time.time()
        frozen = epoch <= extra.theta_freeze_epochs
        tm = train_epoch(model, ema, train_loader, optimizer, device, epoch, args, extra, frozen)
        vm = base.evaluate(eval_model, val_loader, criterion, device, label="val",
                           print_every=0, collect=False)

        cnn_lr = optimizer.param_groups[0]["lr"]
        theta_lr = optimizer.param_groups[1]["lr"]
        th_eval = float(eval_model.learnable_stft.theta_samples())
        th_live = float(model.learnable_stft.theta_samples())
        hop = float(eval_model.learnable_stft.effective_hop_samples())
        last_epoch_time = time.time() - t0
        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={tm['loss']:.5f} | "
            f"train_SSIM={tm['ssim']:.5f} | train_MAE={tm['mae_mps']:.2f} | "
            f"val_SSIM={vm['ssim']:.5f} | val_MAE={vm['mae_mps']:.2f} | "
            f"cnn_lr={cnn_lr:.2e} | theta_lr={theta_lr:.2e} | "
            f"theta(ema)={th_eval:.2f} theta(live)={th_live:.2f} hop={hop:.1f} | "
            f"theta_grad mean={tm['theta_grad_mean']:+.2e} "
            f"|mean|={tm['theta_grad_abs_mean']:.2e}"
            f"{' [theta frozen]' if frozen else ''} | {last_epoch_time:.0f}s",
            flush=True)

        with open(hist, "a") as f:
            f.write(f"{epoch},{tm['mae_mps']},{tm['ssim']},{vm['mae_mps']},{vm['ssim']},"
                    f"{cnn_lr},{theta_lr},"
                    f"{th_eval},{th_live},{hop},{tm['theta_grad_mean']},"
                    f"{tm['theta_grad_abs_mean']},{tm['loss']}\n")

        state = {"epoch": epoch, "model_state_dict": eval_model.state_dict(),
                 "live_model_state_dict": model.state_dict(),
                 "theta_samples": th_eval, "val_metrics": vm, "train_metrics": tm,
                 "alpha": extra.alpha, "config": config}
        torch.save(state, output_dir / "last_model.pt")
        if not math.isfinite(vm["ssim"]):
            raise RuntimeError("Non-finite validation SSIM")
        if vm["ssim"] > best_ssim:
            best_ssim, best_mae, best_epoch = vm["ssim"], vm["mae_mps"], epoch
            torch.save(state, output_dir / "best_model.pt")
            print(f"  New best (EMA) model at epoch {epoch} | val_SSIM={best_ssim:.5f} | val_MAE={best_mae:.2f}", flush=True)

        scheduler.step()

    # ---------------- Final test ----------------
    print("=" * 70)
    print("Loading best model for final test evaluation")
    print("=" * 70, flush=True)
    ck = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    test_eval = base.evaluate(model, test_loader, criterion, device, label="test",
                              print_every=max(args.print_every, 0), collect=True)
    y_true = test_eval.pop("y_true")
    y_pred = test_eval.pop("y_pred")
    tmet = base.regression_metrics_np(y_true, y_pred)
    d_mae, d_ssim, d_bias = base.depthwise_metrics_np(y_true, y_pred)
    gates = model.get_branch_gates().detach().cpu().numpy().tolist()
    tmet.update({
        "loss_mae_mps": float(test_eval["loss"]), "num_test_samples": int(y_true.shape[0]),
        "best_epoch": int(best_epoch), "best_val_ssim": float(best_ssim),
        "best_val_mae_mps_at_best_ssim": float(best_mae),
        "learned_stft_theta_samples": float(model.learnable_stft.theta_samples()),
        "section4_alpha": extra.alpha,
        "section4_effective_hop_samples": float(model.learnable_stft.effective_hop_samples()),
        "learned_branch_gates_time_fft_spectrogram": gates,
    })
    print("TEST RESULTS")
    print(f"Best epoch {best_epoch} | best val SSIM {best_ssim:.5f}")
    print(f"Test MAE  : {tmet['mae_mps']:.3f} m/s")
    print(f"Test RMSE : {tmet['rmse_mps']:.3f} m/s")
    print(f"Test SSIM : {tmet['ssim']:.5f}")
    print(f"Test R2   : {tmet['r2']:.4f}")
    print(f"Gates [time,fft,spec]: {gates}")
    print(f"Learned theta: {tmet['learned_stft_theta_samples']:.2f} samples", flush=True)
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(tmet, f, indent=2)

    base.plot_depthwise_metrics(d_mae, d_ssim, d_bias, str(output_dir))
    base.plot_history(str(hist), str(output_dir))
    base.plot_test_predictions(y_true, y_pred, output_dir=str(output_dir / "test_prediction_plots"),
                               max_examples=args.max_test_plots)

    if args.save_branch_example:
        base.save_example_branch_input_figures(
            test_ds, str(output_dir / "branch_input_example"), model=model, device=device,
            example_index=args.branch_example_index, n_spec_freq=n_spec_freq,
            n_spec_frames=n_spec_frames, spec_freq_min=args.spec_freq_min,
            spec_freq_max=args.spec_freq_max, spec_fs=args.spec_fs, spec_nfft=N,
            expected_time=args.expected_time, receiver_after_removal=args.branch_example_receiver)

    if run_perm:
        rep = base.run_branch_permutation_test(model, test_loader, criterion, device,
                                               str(output_dir / "branch_permutation"),
                                               repeats=args.perm_repeats)
        with open(output_dir / "branch_permutation_report.json", "w") as f:
            json.dump(rep, f, indent=2)

    np.savez_compressed(output_dir / "test_predictions_preview.npz",
                        y_true=y_true[:256].astype(np.float32), y_pred=y_pred[:256].astype(np.float32))
    if args.save_all_test_predictions:
        np.savez_compressed(output_dir / "test_predictions_all.npz",
                            y_true=y_true.astype(np.float32), y_pred=y_pred.astype(np.float32))

    if args.real_field_raw or args.real_field_lisousi:
        real_dir = output_dir / "real_field_predictions"
        tpk = dict(preprocess_kwargs)
        tpk.pop("fft_size_eq_time", None)
        reports = []
        for path, label in [(args.real_field_raw, "drillfield_June28_raw"),
                            (args.real_field_lisousi, "drillfield_June28_lisousi")]:
            reports.append(base.predict_real_field_file(
                model, path, device, str(real_dir), label, expected_time=args.expected_time,
                batch_size=args.batch_size, time_preprocess_kwargs=dict(tpk),
                spec_preprocess_kwargs=dict(spec_preprocess_kwargs),
                spec_kwargs=dict(spec_function_kwargs), max_plots=args.max_real_field_plots))
        with open(real_dir / "real_field_prediction_report.json", "w") as f:
            json.dump(reports, f, indent=2)

    print(f"Outputs saved in: {output_dir}")
    print(f"Total wall time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
