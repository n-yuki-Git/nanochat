"""
Shared training utilities for nanochat training scripts.

Consolidates duplicated patterns from base_train.py, chat_sft.py, and chat_rl.py:
- Wandb initialization
- GPU info setup (peak flops, synchronize/memory helpers)
- Gradient accumulation with optional GradScaler (fp16)
- LR/momentum application to optimizer param groups
- Training metrics (EMA loss, tok/sec, MFU)
- GC management for training loops
- Training cleanup
"""

import gc
import math

import torch
import torch.distributed as dist
import wandb

from nanochat.common import print0, DummyWandb, get_peak_flops, is_ddp_initialized, COMPUTE_DTYPE


# -----------------------------------------------------------------------------
# Wandb initialization

def init_wandb(run_name, project, master_process, user_config):
    """Initialize wandb or a dummy logger.

    Returns a wandb run (or DummyWandb) suitable for .log() / .finish().
    """
    use_dummy = run_name == "dummy" or not master_process
    if use_dummy:
        return DummyWandb()
    return wandb.init(project=project, name=run_name, config=user_config)


# -----------------------------------------------------------------------------
# GPU helpers

def get_gpu_info(device_type):
    """Return (synchronize_fn, get_max_memory_fn, gpu_peak_flops) for the given device.

    For non-CUDA devices, synchronize/get_max_memory are no-ops and peak_flops is inf.
    """
    if device_type == "cuda":
        synchronize = torch.cuda.synchronize
        get_max_memory = torch.cuda.max_memory_allocated
        gpu_device_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_device_name)
        print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        synchronize = lambda: None
        get_max_memory = lambda: 0
        gpu_peak_flops = float('inf')
    return synchronize, get_max_memory, gpu_peak_flops


# -----------------------------------------------------------------------------
# GradScaler

def create_grad_scaler():
    """Create a GradScaler if using fp16, else return None."""
    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
    if scaler is not None:
        print0("GradScaler enabled for fp16 training")
    return scaler


# -----------------------------------------------------------------------------
# Gradient accumulation step

def run_grad_accum_step(model, train_loader, grad_accum_steps, scaler, next_batch_fn):
    """Run forward/backward over grad_accum_steps micro-batches.

    Args:
        model: The compiled model.
        train_loader: Iterator yielding (inputs, targets, ...) batches.
        grad_accum_steps: Number of micro-batches to accumulate.
        scaler: Optional GradScaler for fp16.
        next_batch_fn: Callable that calls next(train_loader) and returns
                       (x, y, *extra). Extra items are passed through.

    Returns:
        (train_loss_detached, extra_from_last_batch)
        where extra_from_last_batch is whatever next_batch_fn returns beyond (x, y).
    """
    train_loss = None
    extra = None
    for micro_step in range(grad_accum_steps):
        batch = next_batch_fn()
        x, y = batch[0], batch[1]
        extra = batch[2:] if len(batch) > 2 else ()
        loss = model(x, y)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
    return train_loss, extra


def optimizer_step_with_scaler(optimizer, scaler):
    """Step optimizer, handling GradScaler and distributed inf synchronization."""
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()


# -----------------------------------------------------------------------------
# LR/momentum scheduling helpers

def apply_lr_multiplier(optimizer, lr_multiplier):
    """Scale all param group LRs by lr_multiplier relative to their initial_lr."""
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lr_multiplier


def apply_muon_momentum(optimizer, momentum):
    """Set momentum for Muon param groups."""
    for group in optimizer.param_groups:
        if group['kind'] == 'muon':
            group["momentum"] = momentum


def apply_muon_weight_decay(optimizer, weight_decay):
    """Set weight_decay for Muon param groups."""
    for group in optimizer.param_groups:
        if group['kind'] == 'muon':
            group["weight_decay"] = weight_decay


def set_initial_lr_fraction(optimizer, fraction):
    """Scale initial LRs by a fraction and store as initial_lr (for SFT/RL warmstart)."""
    for group in optimizer.param_groups:
        group["lr"] = group["lr"] * fraction
        group["initial_lr"] = group["lr"]


# -----------------------------------------------------------------------------
# Training metrics

class TrainingMetrics:
    """Tracks EMA loss and computes throughput metrics during training."""

    def __init__(self, ema_beta=0.9):
        self.ema_beta = ema_beta
        self.smooth_train_loss = 0.0
        self.total_training_time = 0.0
        self._step_count = 0  # number of times update() was called

    def update(self, train_loss_value, dt, step):
        """Update EMA loss and accumulate training time.

        Args:
            train_loss_value: float loss value for the step.
            dt: wall-clock time for the step.
            step: current step number (time only counted after step 10).
        """
        self._step_count += 1
        self.smooth_train_loss = (
            self.ema_beta * self.smooth_train_loss
            + (1 - self.ema_beta) * train_loss_value
        )
        if step > 10:
            self.total_training_time += dt

    @property
    def debiased_loss(self):
        """EMA-debiased smooth loss."""
        return self.smooth_train_loss / (1 - self.ema_beta ** (self._step_count))

    def compute_throughput(self, total_batch_size, num_flops_per_token, dt, gpu_peak_flops, ddp_world_size):
        """Compute tok/sec and MFU for a single step.

        Returns:
            (tok_per_sec, mfu_percent)
        """
        tok_per_sec = int(total_batch_size / dt)
        flops_per_sec = num_flops_per_token * total_batch_size / dt
        mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
        return tok_per_sec, mfu


# -----------------------------------------------------------------------------
# GC management

def gc_setup_after_first_step():
    """Call after the first training step to freeze objects and disable GC."""
    gc.collect()
    gc.freeze()
    gc.disable()


def gc_periodic_collect(step, interval=5000):
    """Periodically collect garbage during long training runs."""
    if step % interval == 0:
        gc.collect()


# -----------------------------------------------------------------------------
# Cleanup

def training_cleanup(wandb_run):
    """Standard cleanup at the end of a training script."""
    wandb_run.finish()
    from nanochat.common import compute_cleanup
    compute_cleanup()
