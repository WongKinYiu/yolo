import csv
import logging
import os
import time

import numpy as np
import torch

from mit_yolo.data.build import make_data_loader, to_device
from mit_yolo.data.datasets.coco import task_class_names
from mit_yolo.engine.inference import inference
from mit_yolo.utils.comm import get_world_size, is_main_process, synchronize
from mit_yolo.utils.metric_logger import MetricLogger


def sam_direction(optimizer, params, inv_scale):
    """The optimizer's own momentum-free step for the current gradients (SOLVER.SAM_GEOMETRY "optimizer"):
    lr * (muon_weight * polar(g) * scale + sgd_weight * g) for Muon matrices (as in MuSGD), lr * g otherwise."""
    from mit_yolo.solver.musgd import orthogonalize

    wanted = {id(p) for p in params}
    out = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            if id(p) not in wanted:
                continue
            g = p.grad.detach().float() * inv_scale
            if group["use_muon"]:
                m = g.reshape(g.shape[0], -1)
                polar = orthogonalize(m[None])[0].float() * max(1, m.shape[0] / m.shape[1]) ** 0.5
                g = optimizer.muon_weight * polar.reshape(g.shape) + optimizer.sgd_weight * g
            out[id(p)] = group["lr"] * g
    return [out[id(p)] for p in params]


def sam_second_pass(model, images, batch, scaler, rho, amp, optimizer=None, geometry="euclid", prefixes=(), net=None):
    """SAM: move to w + rho * d / ||d|| (d = g, or the optimizer's own step for geometry "optimizer"; g of the pass
    just done, loss scaling cancels / is removed), recompute the gradient there and restore w; the optimizer step
    then uses the gradient of the perturbed point. Only parameters under `prefixes` move (all if empty). Skipped on
    overflow. net: the module that runs the forward pass (the DistributedDataParallel wrapper in multi-GPU training)."""
    named = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    params = [p for n, p in named if not prefixes or n.startswith(tuple(prefixes))]
    others = [p for n, p in named if prefixes and not n.startswith(tuple(prefixes))]
    if not params:
        return
    if geometry == "optimizer":
        direction = sam_direction(optimizer, params, 1.0 / scaler.get_scale() if scaler.is_enabled() else 1.0)
    else:
        direction = [p.grad.detach().float() for p in params]
    norm = torch.norm(torch.stack([d.norm() for d in direction]))
    if not torch.isfinite(norm) or norm == 0:
        return
    with torch.no_grad():
        saved = [p.detach().clone() for p in params]  # exact restore
        for p, d in zip(params, direction):
            p.add_((d * (rho / norm)).to(p.dtype))
    for p in params + others:
        p.grad = None
    with torch.autocast("cuda", enabled=amp):
        loss, _ = (net or model)(images, batch)
    scaler.scale(loss * get_world_size()).backward()
    with torch.no_grad():
        for p, w in zip(params, saved):
            p.copy_(w)


def do_train(cfg, model, train_loader, val_loader, optimizer, scheduler, scaler, ema, checkpointer, device,
             start_epoch=0, best_fitness=-1.0, teacher=None, ddp=None):
    """
    Epoch loop: per iteration warmup / AMP forward-backward (with the frozen teacher's outputs in the batch) / SAM /
    grad clip / optimizer step / EMA update; per epoch o2m-weight decay, EMA evaluation (fp16), checkpoint and
    best-weights selection on the model's fitness metric (detection: o2m mAP50-95).
    Multi-GPU (ddp, the DistributedDataParallel wrapper of model): the forward / backward passes go through ddp, the
    loss is multiplied by the world size (gradients are averaged over processes, as in a single-GPU batch), and
    evaluation, logging of results and checkpoints happen on the main process only.
    """
    net = ddp if ddp is not None else model
    world = get_world_size()
    logger = logging.getLogger("mit_yolo.trainer")
    s = cfg.SOLVER
    iters_per_epoch = len(train_loader)
    accumulate = max(round(s.NOMINAL_BATCH_SIZE / s.IMS_PER_BATCH), 1)
    last_step = -1
    names = task_class_names(cfg.MODEL.TASK, cfg.MODEL.NUM_CLASSES)
    logger.info(f"Start training: {s.MAX_EPOCHS} epochs x {iters_per_epoch} iterations, "
                f"{scheduler.warmup_iters} warmup iterations")
    for epoch in range(start_epoch, s.MAX_EPOCHS):
        close_epoch = s.MAX_EPOCHS - s.CLOSE_MOSAIC_EPOCHS
        if epoch >= close_epoch and (epoch == close_epoch or epoch == start_epoch):
            logger.info("Closing mosaic: mosaic / copy-paste / mixup / cutmix off for the remaining epochs")
            if train_loader._iterator is not None:
                train_loader._iterator._shutdown_workers()
            train_loader = make_data_loader(cfg, True, train_loader.dataset, close_mosaic=True, seed_offset=epoch)
        scheduler.start_epoch(epoch)
        if isinstance(train_loader.sampler, torch.utils.data.DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        meters = MetricLogger()
        start = time.time()
        for i, batch in enumerate(train_loader):
            iteration = i + iters_per_epoch * epoch
            if iteration < scheduler.warmup_iters:
                accumulate = max(1, int(np.interp(iteration, [0, scheduler.warmup_iters],
                                                  [1, s.NOMINAL_BATCH_SIZE / s.IMS_PER_BATCH]).round()))
            scheduler.step(iteration, epoch)
            batch = to_device(batch, device)
            images = batch["img"].float() / 255
            with torch.autocast("cuda", enabled=s.AMP):
                if teacher is not None:
                    with torch.no_grad():
                        batch["teacher"] = teacher.forward_raw(images)
                loss, loss_items = net(images, batch)
            scaler.scale(loss * world if world > 1 else loss).backward()
            if 0 <= s.SAM_START_EPOCH <= epoch and iteration - last_step >= accumulate:
                sam_second_pass(model, images, batch, scaler, s.SAM_RHO, s.AMP, optimizer, s.SAM_GEOMETRY,
                                s.SAM_PREFIXES, net)
            if iteration - last_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=s.CLIP_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)
                last_step = iteration
            meters.update(**{k: v.item() for k, v in loss_items.items()})
            if is_main_process() and (i % cfg.LOG_PERIOD == 0 or i == iters_per_epoch - 1):
                logger.info(f"epoch: {epoch + 1}/{s.MAX_EPOCHS}  iter: {i + 1}/{iters_per_epoch}  {meters}  "
                            f"instances: {len(batch['cls'])}  lr: {optimizer.param_groups[-1]['lr']:.6f}  "
                            f"time/iter: {(time.time() - start) / (i + 1):.3f}s  "
                            f"max mem: {torch.cuda.max_memory_allocated(device) / 1024**3:.1f}G")
        model.loss_evaluator.step_epoch()
        train_time = time.time() - start

        final = epoch + 1 == s.MAX_EPOCHS
        if is_main_process():
            metrics = {}
            if (epoch + 1) % cfg.TEST.EVAL_PERIOD == 0 or final:
                metrics = inference(ema.ema, val_loader, device, half=s.AMP)
                logger.info("Validation: " + "  ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
            fitness = metrics.get(getattr(model, "fitness_key", "o2m/mAP50-95"), -1.0)
            is_best = fitness > best_fitness
            best_fitness = max(best_fitness, fitness)
            row = {"epoch": epoch + 1, "train_time": round(train_time, 1),
                   **{k: round(m.global_avg, 5) for k, m in meters.meters.items()},
                   **{k: round(v, 5) for k, v in metrics.items()},
                   "lr": optimizer.param_groups[-1]["lr"], "o2m_weight": getattr(model.loss_evaluator, "o2m_weight", 0.0)}
            path = os.path.join(cfg.OUTPUT_DIR, "results.csv")
            write_header = not os.path.isfile(path)
            with open(path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            if (epoch + 1) % s.CHECKPOINT_PERIOD == 0 or final:
                checkpointer.save("model_last", epoch=epoch, best_fitness=best_fitness, metrics=metrics)
            meta = {"epoch": epoch + 1, "metrics": metrics}
            checkpointer.save_weights("model_final" if final else "model_ema_last", ema.ema.state_dict(), names, meta)
            if is_best:
                checkpointer.save_weights("model_best", ema.ema.state_dict(), names, meta)
                logger.info(f"New best {getattr(model, 'fitness_key', 'o2m/mAP50-95')} {fitness:.4f} at epoch {epoch + 1}")
        synchronize()
    return best_fitness
