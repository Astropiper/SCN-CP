"""Run a class-incremental SCN-CP experiment on cached encoder tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Iterable, Iterator
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import discrimination, pairwise
from .correction import CorrectionStage, control_schedule
from .features import FeatureCache
from .losses import species_separation
from .metrics import evaluate, evaluate_separation
from .model import DESCRIPTOR_SOURCES, BirdClassifier
from .protocol import IncrementalProtocol, make_protocol
from .replay import ReplayBuffer
from .runtime import resolve_device, transfer_tokens
from .sampling import adaptive_batches, allocate_epoch
from .sparse_memory import StageMemory, prepare_memory


WEIGHT_DECAY = 0.01
RARE_ACTIVATION_THRESHOLD = 0.20
RARE_ACTIVATION_WEIGHT = 0.15


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache", type=Path, required=True, help="Directory created by the cache command.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for metrics, plots, and checkpoint.")
    parser.add_argument("--save-base", action="store_true", default=argparse.SUPPRESS,
                        help="Also save the first-stage classifier restricted to the base classes.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--replay-mib", type=float, default=376.5, help="Replay capacity in MiB.")
    parser.add_argument("--memory-mask", choices=("off", "full", "random", "bottom"), default=argparse.SUPPRESS,
                        help="After each stage, consolidate full or masked training inputs (default: off).")
    parser.add_argument("--memory-drop-fraction", type=float, default=argparse.SUPPRESS,
                        help="Fraction of patches to zero per sample; preserves CLS (default: 0.5).")
    parser.add_argument("--consolidation-epochs", type=int, default=argparse.SUPPRESS,
                        help="Fixed extra epochs after each stage (default: 2). Zero only updates replay.")
    parser.add_argument("--base-classes", type=int, default=100,
                        help="Initial class count. Use the full class count and --no-replay for joint training.")
    parser.add_argument("--classes-per-stage", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--evaluate-on", choices=("validation", "test"), default="test")
    parser.add_argument("--epochs", type=int, default=10, help="Maximum epochs per stage (fixed if both adaptive options are off).")
    parser.add_argument("--incremental-epochs", type=int, default=argparse.SUPPRESS,
                        help="Override --epochs after the base stage.")
    parser.add_argument("--adaptive-sampling", action=argparse.BooleanOptionalAction, default=True,
                        help="Allocate draws by validation class accuracy.")
    parser.add_argument("--adaptive-stopping", action=argparse.BooleanOptionalAction, default=True,
                        help="Stop stages using validation accuracy and select a checkpoint at the epoch cap.")
    parser.add_argument("--min-epochs", type=int, default=5, help="Minimum epochs before stopping on targets, capped by --epochs.")
    parser.add_argument("--review-threshold", type=float, default=0.95, help="Class validation accuracy at which to pause sampling.")
    parser.add_argument("--new-accuracy-target", type=float, default=0.90, help="New-class validation macro accuracy target.")
    parser.add_argument("--max-old-accuracy-drop", type=float, default=0.02, help="Allowed old-class validation macro accuracy drop per stage.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size, doubled when replay examples are available.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dg-width", type=int, default=2048)
    parser.add_argument("--descriptor-dim", type=int, default=128)
    parser.add_argument("--local-queries", type=int, default=4)
    parser.add_argument("--descriptor-source", choices=DESCRIPTOR_SOURCES, default=argparse.SUPPRESS,
                        help="Source of the classifier descriptors (default: full).")
    parser.add_argument("--patch-noise-std", type=float, default=argparse.SUPPRESS,
                        help="Gaussian noise std relative to each image's patch RMS during regular training (default: 0).")
    parser.add_argument("--active-fraction", type=float, default=0.10)
    parser.add_argument("--rare-activation-start-epoch", type=int, default=argparse.SUPPRESS,
                        help="First regular epoch of each stage with a DG rarity penalty (default: off).")
    parser.add_argument("--rare-activation-threshold", type=float, default=argparse.SUPPRESS,
                        help="Penalize Top-k units below this same-class frequency (default: 0.20).")
    parser.add_argument("--rare-activation-weight", type=float, default=argparse.SUPPRESS,
                        help="Coefficient of the regular DG rarity penalty (default: 0.15).")
    parser.add_argument("--spike-steps", type=int, default=0,
                        help="LIF steps per image. Zero keeps the original analog projection.")
    parser.add_argument("--spike-competition", choices=("readout", "step", "both"), default="readout",
                        help="For spiking DG, apply top-k to final counts, each step, or both.")
    parser.add_argument("--separation-weight", type=float, default=0.0,
                        help="Weight of the hard-negative ranking loss (0 uses cross-entropy alone).")
    parser.add_argument("--separation-margin", type=float, default=0.15,
                        help="Required cosine advantage over the hard negative.")
    parser.add_argument("--separation-target", choices=("embedding", "class-score"), default="embedding",
                        help="Rank sample similarities or the correct and competing species scores.")
    parser.add_argument("--pair-count", type=int, default=25, help="Confusing class pairs to evaluate, or zero to skip.")
    parser.add_argument("--pair-feature", choices=("cls", "patch-mean"), default=argparse.SUPPRESS,
                        help="Frozen validation feature used to select confusing pairs (default: cls).")
    parser.add_argument("--correction", choices=("off", "all", "projection"), default="off",
                        help="Extra step on a misclassified pair. Update all trainable layers or just the projection.")
    parser.add_argument("--correction-start-epoch", type=int, default=2)
    parser.add_argument("--correction-per-class", type=int, default=4, help="Includes the misclassified anchor.")
    parser.add_argument("--correction-lr-scale", type=float, default=0.3)
    parser.add_argument("--random-control-from", type=Path,
                        help="Use random pairs at the same steps and old/new ratios as a targeted run directory.")
    discrimination.add_arguments(parser)
    pairwise.add_arguments(parser)
    parser.set_defaults(handler=run_training)


def _fixed_batches(
    cache: FeatureCache,
    train_indices: np.ndarray,
    replay: ReplayBuffer | None,
    rng: np.random.Generator,
    batch_size: int,
    memory: StageMemory | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, np.ndarray, int]]:
    read_new = cache.read if memory is None else memory.read
    shuffled_indices = rng.permutation(train_indices)
    for offset in range(0, len(shuffled_indices), batch_size):
        indices = shuffled_indices[offset : offset + batch_size]
        tokens = read_new(indices)
        labels = torch.from_numpy(cache.labels[indices])
        row_ids = indices
        new_count = len(labels)
        if replay is not None and len(replay):
            replay_rows = replay.sample_indices(new_count)
            replay_tokens, replay_labels = replay.read(replay_rows)
            tokens = torch.cat((tokens, replay_tokens))
            labels = torch.cat((labels, replay_labels))
            # Cache and replay row IDs occupy disjoint ranges within the batch.
            row_ids = np.concatenate((row_ids, -1 - replay_rows))
        yield tokens, labels, row_ids, new_count


def _perturb_patches(tokens: torch.Tensor, relative_std: float, generator: torch.Generator) -> torch.Tensor:
    patches = tokens[:, 1:]
    rms = torch.linalg.vector_norm(patches, dim=(1, 2), keepdim=True) / math.sqrt(patches.shape[1] * patches.shape[2])
    noise = torch.randn(patches.shape, device=generator.device, dtype=patches.dtype, generator=generator)
    noisy_patches = noise.to(patches.device).mul_(rms * relative_std).add_(patches)
    return torch.cat((tokens[:, :1], noisy_patches), dim=1)


def _fit_epoch(
    model: BirdClassifier,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor, np.ndarray, int | None]],
    class_to_column: torch.Tensor,
    seen_count: int,
    device: torch.device,
    separation_weight: float,
    separation_margin: float,
    separation_target: str,
    correction: CorrectionStage | None = None,
    errors: pairwise.ErrorHistory | None = None,
    *,
    patch_noise_std: float = 0.0,
    noise_generator: torch.Generator | None = None,
    rare_activation: discrimination.RareActivationStats | None = None,
    rare_threshold: float = RARE_ACTIVATION_THRESHOLD,
    rare_weight: float = RARE_ACTIVATION_WEIGHT,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    model.train()
    loss_sum = torch.zeros((), device=device)
    separation_totals = torch.zeros(4, device=device) if separation_weight else None
    rare_total = torch.zeros((), device=device) if rare_activation is not None else None
    weight_sum = 0
    for batch, (tokens, labels, row_ids, new_count) in enumerate(batches):
        targets = class_to_column[labels.to(device)]
        optimizer.zero_grad(set_to_none=True)
        tokens = transfer_tokens(tokens, device)
        if noise_generator is not None:
            tokens = _perturb_patches(tokens, patch_noise_std, noise_generator)
        if rare_activation is None:
            embeddings = model.encode(tokens)
        else:
            response = model.responses(tokens)
            embeddings = model.compete(response)
        logits = model.classify(embeddings)[:, :seen_count]
        if errors is not None:
            errors.observe(row_ids, logits, targets)
        if new_count is not None and new_count < len(labels):
            loss = F.cross_entropy(logits[:new_count], targets[:new_count])
            replay_loss = F.cross_entropy(logits[new_count:], targets[new_count:])
            loss = (loss + replay_loss) / 2
            weight = new_count
        else:
            loss = F.cross_entropy(logits, targets)
            weight = len(labels)
        if rare_activation is not None:
            penalty = rare_activation.penalty(response, embeddings, targets, row_ids, model.active_units, rare_threshold)
            loss = loss + rare_weight * penalty
            rare_total += penalty.detach() * weight
        if separation_totals is not None:
            class_scores = logits / model.logit_scale if separation_target == "class-score" else None
            separation_sum, valid, violations = species_separation(
                embeddings, tokens[:, 0], targets, torch.as_tensor(row_ids, device=device), separation_margin,
                class_scores=class_scores,
            )
            loss = loss + separation_weight * (separation_sum / valid.clamp_min(1))
            separation_totals[:3] += torch.stack((separation_sum.detach(), valid, violations))
            separation_totals[3] += len(labels)
        loss.backward()
        optimizer.step()
        if correction is not None:
            correction.step(batch, logits, labels, row_ids)
        loss_sum += loss.detach() * weight
        weight_sum += weight
    return loss_sum / weight_sum, separation_totals, rare_total / weight_sum if rare_total is not None else None


def _macro_accuracy(accuracies: list[float | None]) -> float | None:
    observed = [accuracy for accuracy in accuracies if accuracy is not None]
    return sum(observed) / len(observed) if observed else None


def _balanced_accuracy(old: float | None, new: float | None) -> float | None:
    if old is None or new is None:
        return new if old is None else old
    return 2 * old * new / (old + new) if old + new else 0.0


def _fit_stage(
    model: BirdClassifier,
    optimizer: torch.optim.Optimizer,
    cache: FeatureCache,
    protocol: IncrementalProtocol,
    train_indices: np.ndarray,
    class_to_column: torch.Tensor,
    old_count: int,
    seen_count: int,
    replay: ReplayBuffer | None,
    previous_validation: dict | None,
    rng: np.random.Generator,
    device: torch.device,
    args: argparse.Namespace,
    correction: CorrectionStage | None = None,
    control: list | None = None,
    event_log: list | None = None,
    errors: pairwise.ErrorHistory | None = None,
    *,
    patch_noise_std: float = 0.0,
    noise_generator: torch.Generator | None = None,
) -> tuple[dict, dict | None]:
    check_validation = args.adaptive_sampling or args.adaptive_stopping
    old_accuracies = previous_validation["class_accuracy"] if previous_validation else []
    old_reference = _macro_accuracy(old_accuracies)
    initial_accuracy = old_accuracies + [None] * (seen_count - len(old_accuracies))
    class_accuracy = initial_accuracy
    has_replay = replay is not None and len(replay) > 0
    new_pool_size = len(train_indices)
    draw_budget = new_pool_size * (2 if has_replay else 1)
    batch_size = args.batch_size * (2 if has_replay else 1)
    if args.adaptive_sampling:
        labels = cache.labels[train_indices]
        if has_replay:
            labels = np.concatenate((labels, replay.labels))
        pool_columns = protocol.class_to_column[labels]
    rare_start = getattr(args, "rare_activation_start_epoch", None)
    rare_threshold = getattr(args, "rare_activation_threshold", RARE_ACTIVATION_THRESHOLD)
    rare_weight = getattr(args, "rare_activation_weight", RARE_ACTIVATION_WEIGHT)

    losses = []
    optimizer_steps = new_train_draws = replay_train_draws = 0
    separation_history = []
    correction_history = []
    rare_epochs = []
    rare_penalties = []
    history = []
    validation = None
    best_score = -1.0
    best_checkpoint = None
    stop_reason = "epoch_limit" if check_validation else "fixed_epochs"
    epochs = getattr(args, "incremental_epochs", args.epochs) if old_count else args.epochs
    for epoch in range(1, epochs + 1):
        if args.adaptive_sampling:
            draws = allocate_epoch(pool_columns, class_accuracy, draw_budget, args.review_threshold, rng)
            if not len(draws):
                stop_reason = "no_eligible_samples"
                break
            batches = adaptive_batches(cache, train_indices, replay, draws, batch_size)
            new_draws = int(np.count_nonzero(draws < new_pool_size))
            step = {
                "class_train_draws": np.bincount(pool_columns[draws], minlength=seen_count).tolist(),
                "new_train_draws": new_draws,
                "replay_train_draws": len(draws) - new_draws,
            }
        else:
            batches = _fixed_batches(cache, train_indices, replay, rng, args.batch_size)
            step = {"new_train_draws": new_pool_size, "replay_train_draws": draw_budget - new_pool_size}

        new_train_draws += step["new_train_draws"]
        replay_train_draws += step["replay_train_draws"]
        optimizer_steps += math.ceil((step["new_train_draws"] + step["replay_train_draws"]) / batch_size)
        if correction is not None:
            correction.start_epoch(control[epoch - 1] if control is not None else None)
        rarity = None
        if rare_start is not None and epoch >= rare_start and rare_weight:
            rarity = discrimination.RareActivationStats.measure(
                model, cache, train_indices, replay, class_to_column, seen_count, device, batch_size,
            )
        loss, separation_stats, rare_penalty = _fit_epoch(
            model, optimizer, batches, class_to_column, seen_count, device,
            args.separation_weight, args.separation_margin, args.separation_target,
            correction if epoch >= args.correction_start_epoch else None,
            errors,
            patch_noise_std=patch_noise_std,
            noise_generator=noise_generator,
            rare_activation=rarity,
            rare_threshold=rare_threshold,
            rare_weight=rare_weight,
        )
        if rare_penalty is not None:
            rare_epochs.append(epoch)
            rare_penalties.append(rare_penalty)
        if correction is not None:
            correction_history.append(correction.summary())
            assert event_log is not None
            event_log.append(correction.events)
        losses.append(loss)
        if separation_stats is not None:
            separation_history.append(separation_stats)
        if not check_validation:
            continue

        validation = evaluate(
            model, cache, protocol.validation_indices, protocol.class_to_column, seen_count, device, batch_size, old_count,
        )
        class_accuracy = validation["class_accuracy"]
        old_macro = _macro_accuracy(class_accuracy[:old_count])
        new_macro = _macro_accuracy(class_accuracy[old_count:])
        old_target_met = old_count == 0 or (
            old_macro is not None and old_reference is not None
            and old_macro >= old_reference - args.max_old_accuracy_drop
        )
        targets_met = (
            all(accuracy is not None for accuracy in class_accuracy)
            and new_macro is not None and new_macro >= args.new_accuracy_target
            and old_target_met
        )
        history.append({
            "epoch": epoch,
            **step,
            "validation_class_accuracy": class_accuracy,
            "validation_old_macro_accuracy": old_macro,
            "validation_new_macro_accuracy": new_macro,
            "targets_met": targets_met,
        })
        if args.adaptive_stopping:
            if epoch >= min(args.min_epochs, epochs) and targets_met:
                stop_reason = "targets_met"
                break
            score = _balanced_accuracy(old_macro, new_macro)
            if score is not None and score >= best_score:
                best_score = score
                best_checkpoint = (
                    epoch, validation, deepcopy((model.state_dict(), optimizer.state_dict())),
                )

    selected_epoch = len(losses)
    if stop_reason != "targets_met" and best_checkpoint is not None:
        selected_epoch, validation, (model_state, optimizer_state) = best_checkpoint
        if selected_epoch != len(losses):
            model.load_state_dict(model_state)
            optimizer.load_state_dict(optimizer_state)
    epoch_losses = torch.stack(losses).tolist()
    metrics = {
        "train_loss": sum(epoch_losses) / len(epoch_losses),
        "epoch_train_losses": epoch_losses,
        "epochs_trained": len(epoch_losses),
        "selected_epoch": selected_epoch,
        "stop_reason": stop_reason,
        "optimizer_steps": optimizer_steps,
        "new_train_draws": new_train_draws,
        "replay_train_draws": replay_train_draws,
    }
    if correction_history:
        metrics["epoch_correction"] = correction_history
    if rare_start is not None:
        metrics["rare_activation"] = {
            "epochs": rare_epochs,
            "epoch_unweighted_losses": torch.stack(rare_penalties).tolist() if rare_penalties else [],
            "reference_current_draws": len(rare_epochs) * new_pool_size,
            "reference_replay_draws": len(rare_epochs) * (len(replay) if has_replay else 0),
        }
    if separation_history:
        metrics["epoch_separation"] = [
            {
                "loss": penalty_sum / valid if valid else 0.0,
                "anchors": int(anchors),
                "valid_anchors": int(valid),
                "margin_violations": int(violations),
            }
            for penalty_sum, valid, violations, anchors in torch.stack(separation_history).tolist()
        ]
    if check_validation:
        metrics.update({
            "initial_validation_class_accuracy": initial_accuracy,
            "old_validation_macro_reference": old_reference,
            "epoch_history": history,
        })
    return metrics, validation


def _forgetting(stages: list[dict]) -> float | None:
    final = stages[-1]
    drops = []
    for column in range(final["first_new_column"]):
        current = final["class_accuracy"][column]
        earlier = [
            stage["class_accuracy"][column]
            for stage in stages[:-1]
            if column < len(stage["class_accuracy"]) and stage["class_accuracy"][column] is not None
        ]
        if current is not None and earlier:
            drops.append(max(earlier) - current)
    return sum(drops) / len(drops) if drops else None


def _write_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_checkpoint(path: Path, model: BirdClassifier, run: dict, seen: int) -> None:
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    if seen < len(run["class_order"]):
        state["class_weights"] = state["class_weights"][:seen].clone()
    torch.save({
        "format_version": run["format_version"],
        "model_state_dict": state,
        "model_args": dict(run["model_args"], num_classes=seen),
        "class_order": run["class_order"][:seen],
        "class_names": run["class_names"][:seen],
        "encoder_cache": run["encoder_cache"],
    }, path)


def run_training(args: argparse.Namespace) -> None:
    if getattr(args, "incremental_epochs", args.epochs) < 1:
        raise ValueError("--incremental-epochs must be positive.")
    discrimination.validate(args)
    rare_start = getattr(args, "rare_activation_start_epoch", None)
    rare_threshold = getattr(args, "rare_activation_threshold", RARE_ACTIVATION_THRESHOLD)
    rare_weight = getattr(args, "rare_activation_weight", RARE_ACTIVATION_WEIGHT)
    if rare_start is not None and (not args.dg or args.spike_steps or not 1 <= rare_start <= args.epochs):
        raise ValueError("--rare-activation-start-epoch requires analog DG and an epoch within --epochs.")
    if not 0 < rare_threshold <= 1 or not math.isfinite(rare_weight) or rare_weight < 0:
        raise ValueError("The rarity threshold must be in (0, 1] and the penalty weight finite and nonnegative.")
    memory_mode = getattr(args, "memory_mask", "off")
    drop_fraction = getattr(args, "memory_drop_fraction", 0.5)
    consolidation_epochs = getattr(args, "consolidation_epochs", 2)
    if not 0 < drop_fraction < 1 or consolidation_epochs < 0:
        raise ValueError("Use a memory drop fraction in (0, 1) and nonnegative consolidation epochs.")
    if memory_mode == "bottom" and args.spike_steps:
        raise ValueError("Bottom-k contribution scoring requires an analog projection.")
    pair_variant = getattr(args, "pair_refinement", None)
    if pair_variant and args.discrimination != "off":
        raise ValueError("Choose only one second phase: --pair-refinement or --discrimination.")
    if min(args.epochs, args.min_epochs, args.batch_size) < 1 or args.pair_count < 0:
        raise ValueError("--epochs, --min-epochs, and --batch-size must be positive; --pair-count must be nonnegative.")
    if not 0 < args.review_threshold <= 1:
        raise ValueError("--review-threshold must be in (0, 1].")
    if not 0 <= args.new_accuracy_target <= 1 or not 0 <= args.max_old_accuracy_drop <= 1:
        raise ValueError("--new-accuracy-target and --max-old-accuracy-drop must be in [0, 1].")
    if args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--seed must be nonnegative and --lr must be finite and positive.")
    if not math.isfinite(args.replay_mib) or args.replay_mib < 0:
        raise ValueError("--replay-mib must be finite and nonnegative.")
    if not math.isfinite(args.separation_weight) or args.separation_weight < 0:
        raise ValueError("--separation-weight must be finite and nonnegative.")
    patch_noise_std = getattr(args, "patch_noise_std", 0.0)
    if not math.isfinite(patch_noise_std) or patch_noise_std < 0:
        raise ValueError("--patch-noise-std must be finite and nonnegative.")
    if not 0 < args.separation_margin <= 1:
        raise ValueError("--separation-margin must be in (0, 1].")

    if args.correction_start_epoch < 1 or args.correction_per_class < 2:
        raise ValueError("Start correction at epoch 1 or later with at least 2 examples per class.")
    if not math.isfinite(args.correction_lr_scale) or args.correction_lr_scale <= 0:
        raise ValueError("--correction-lr-scale must be finite and positive.")
    if args.random_control_from and args.correction == "off":
        raise ValueError("--random-control-from requires --correction all or projection.")

    from .plots import save_training_plots

    device = resolve_device(args.device)
    print(f"Training device: {device} (requested {args.device}, PyTorch {torch.__version__})", flush=True)
    cache = FeatureCache(args.cache)
    if memory_mode in {"bottom", "random"} and cache.num_patches < 2:
        raise ValueError("Sparse memory requires at least two patch tokens")
    protocol = make_protocol(
        cache.labels,
        cache.is_train,
        base_classes=args.base_classes,
        classes_per_stage=args.classes_per_stage,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    evaluation_indices = protocol.test_indices if args.evaluate_on == "test" else protocol.validation_indices
    evaluation_columns = protocol.class_to_column[cache.labels[evaluation_indices]]
    if not np.any(evaluation_columns < len(protocol.stages[0])):
        raise ValueError(f"The {args.evaluate_on} split has no base-class examples to evaluate.")
    model_args = {
        "num_classes": len(protocol.class_order),
        "feature_dim": cache.feature_dim,
        "local_queries": args.local_queries,
        "descriptor_dim": args.descriptor_dim,
        "dg_width": args.dg_width,
        "active_fraction": args.active_fraction,
        "dg": args.dg,
    }
    if args.spike_steps or args.spike_competition != "readout":
        model_args.update(spike_steps=args.spike_steps, spike_competition=args.spike_competition)
    descriptor_source = getattr(args, "descriptor_source", "full")
    if descriptor_source != "full":
        model_args["descriptor_source"] = descriptor_source
    torch.manual_seed(args.seed)
    model = BirdClassifier(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng([args.seed, 1])
    noise_generator = None
    if patch_noise_std:
        noise_seed = np.random.SeedSequence([args.seed, 4]).generate_state(1, dtype=np.uint64).item()
        # MPS cannot use an explicit generator on all supported PyTorch versions.
        generator_device = "cpu" if device.type == "mps" else device
        noise_generator = torch.Generator(device=generator_device).manual_seed(noise_seed)
    budget_bytes = int(args.replay_mib * 1024**2) if args.replay else 0
    replay = None
    if budget_bytes:
        replay = ReplayBuffer(
            feature_shape=(1 + cache.num_patches, cache.feature_dim),
            budget_bytes=budget_bytes,
            seed=args.seed,
        )
    class_to_column = torch.as_tensor(protocol.class_to_column, dtype=torch.long, device=device)
    class_order = protocol.class_order.tolist()
    class_names = [cache.class_names[class_id] for class_id in class_order]
    training_config = {
        name: str(value.expanduser().resolve()) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if name != "handler"
    }
    run = {
        "format_version": 1,
        "arguments": training_config,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "encoder_cache": cache.metadata,
        "model_args": model_args,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_protocol": "joint" if len(protocol.stages) == 1 else "incremental",
        "split_sha256": {
            name: hashlib.sha256(
                np.column_stack((cache.image_ids[rows], cache.labels[rows])).astype("<i8").tobytes()
            ).hexdigest()
            for name, rows in (("train", protocol.train_indices), ("validation", protocol.validation_indices),
                               ("test", protocol.test_indices))
        },
        "active_units": model.active_units,
        "optimizer": {"name": "AdamW", "retain_across_stages": True, "weight_decay": WEIGHT_DECAY},
        "class_order": class_order,
        "class_names": class_names,
        "stages": [new_classes.tolist() for new_classes in protocol.stages],
        "split_sizes": {
            "train": len(protocol.train_indices),
            "validation": len(protocol.validation_indices),
            "test": len(protocol.test_indices),
        },
        "replay_budget_bytes": budget_bytes,
    }
    if pair_variant:
        run["pair_refinement"] = dict(variant=pair_variant, **pairwise.settings(pair_variant))
    if rare_start is not None:
        run["rare_activation"] = {
            "start_epoch": rare_start,
            "frequency_threshold": rare_threshold,
            "loss_weight": rare_weight,
            "reference": "each epoch's current training and in-budget replay rows, clean and counted once",
            "exclude_anchor": True,
        }
    if noise_generator is not None:
        run["patch_noise"] = {
            "distribution": "independent zero-mean Gaussian per patch coordinate",
            "scale": "standard deviation relative to per-image RMS across all patch coordinates",
            "scope": "current and replay inputs during regular training",
            "seed": noise_generator.initial_seed(),
            "generator_device": str(noise_generator.device),
        }
    if memory_mode != "off":
        run["sparse_memory"] = {
            "mode": memory_mode, "drop_fraction": drop_fraction, "consolidation_epochs": consolidation_epochs,
            "objective": "seen-class cross-entropy", "input": "zeroed spatial encoder tokens with intact CLS",
            "bottom_score": "mean absolute local Softplus effect across clean active units",
            "replay_storage": "dense FP16 tokens at matched class quotas",
        }
    if args.correction != "off":
        run["correction_optimizer"] = {
            "name": "AdamW", "retain_across_stages": False, "weight_decay": WEIGHT_DECAY,
            "lr": args.lr * args.correction_lr_scale, "objective": "seen-class cross-entropy",
        }
    control = control_schedule(args.random_control_from.expanduser(), run) if args.random_control_from else None
    events = []
    output = args.output.expanduser()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "run.json", run)

    start = time.perf_counter()
    stage_metrics = []
    seen_count = 0
    previous_validation = None
    for step, new_classes in enumerate(protocol.stages, start=1):
        old_count = seen_count
        seen_count += len(new_classes)
        train_indices = protocol.train_indices[np.isin(cache.labels[protocol.train_indices], new_classes)]
        replay_samples_before_stage = len(replay) if replay is not None else 0
        print(f"Stage {step}/{len(protocol.stages)}: training on {len(train_indices)} new examples", flush=True)
        correction = None
        if args.correction != "off":
            events.append([])
            correction = CorrectionStage(
                model, cache, train_indices, replay, protocol.class_order, seen_count,
                np.random.default_rng([args.seed, 2, step]), args.correction,
                args.lr * args.correction_lr_scale, WEIGHT_DECAY, args.correction_per_class,
            )
        errors = pairwise.ErrorHistory() if pair_variant else None
        training, previous_validation = _fit_stage(
            model, optimizer, cache, protocol, train_indices, class_to_column, old_count, seen_count,
            replay, previous_validation, rng, device, args, correction,
            control[step - 1] if control is not None else None, events[-1] if events else None, errors,
            patch_noise_std=patch_noise_std, noise_generator=noise_generator,
        )
        if errors is not None:
            training["pair_refinement"] = pairwise.refine(
                model, cache, train_indices, replay, protocol, seen_count, device,
                run["pair_refinement"], errors, args.seed, step)
        if args.discrimination != "off":
            phase = discrimination.refine(model, cache, protocol, train_indices, replay, seen_count,
                                          old_count, device, args, step)
            training["discrimination"] = phase
            print(f"  Discrimination: {len(phase['rounds'])} rounds, selected {phase['selected_round']}"
                  f" ({phase['stop_reason']})", flush=True)
        if (pair_variant or args.discrimination != "off") and previous_validation is not None:
            previous_validation = evaluate(model, cache, protocol.validation_indices,
                protocol.class_to_column, seen_count, device, args.batch_size, old_count)
        memory = None
        if memory_mode != "off":
            summary = {}
            if memory_mode in {"random", "bottom"}:
                memory, summary = prepare_memory(
                    model, cache, train_indices, seen_count, device, args.batch_size,
                    memory_mode, drop_fraction, np.random.default_rng([args.seed, 3, step]),
                )
            before = previous_validation
            if before is None and len(protocol.validation_indices):
                before = evaluate(model, cache, protocol.validation_indices, protocol.class_to_column,
                                  seen_count, device, args.batch_size, old_count)
            losses = []
            for _ in range(consolidation_epochs):
                batches = _fixed_batches(cache, train_indices, replay, rng, args.batch_size, memory)
                loss, _, _ = _fit_epoch(model, optimizer, batches, class_to_column, seen_count, device,
                                        0.0, args.separation_margin, args.separation_target)
                losses.append(loss)
            after = before
            if losses and before is not None:
                after = evaluate(model, cache, protocol.validation_indices, protocol.class_to_column,
                                 seen_count, device, args.batch_size, old_count)
            previous_validation = after
            draws = consolidation_epochs * len(train_indices)
            training["memory_consolidation"] = {
                **summary,
                "epochs": consolidation_epochs,
                "epoch_train_losses": torch.stack(losses).tolist() if losses else [],
                "optimizer_steps": consolidation_epochs * math.ceil(len(train_indices) / args.batch_size),
                "new_train_draws": draws,
                "replay_train_draws": draws if replay_samples_before_stage else 0,
                "validation_accuracy_before": before["accuracy"] if before is not None else None,
                "validation_accuracy_after": after["accuracy"] if after is not None else None,
            }
        scores = previous_validation if args.evaluate_on == "validation" else None
        if scores is None:
            scores = evaluate(
                model, cache, evaluation_indices, protocol.class_to_column, seen_count, device, args.batch_size, old_count,
            )
        if step == 1 and getattr(args, "save_base", False):
            _save_checkpoint(output / "base.pt", model, run, seen_count)
        if replay is not None:
            replay.update(cache, train_indices, read_new=memory.read if memory is not None else None)
        stage_metrics.append({
            "stage": step,
            "seen_classes": seen_count,
            "new_classes": new_classes.tolist(),
            "first_new_column": old_count,
            "training_pool_size": len(train_indices),
            "replay_samples_before_stage": replay_samples_before_stage,
            "replay_samples_after_stage": len(replay) if replay is not None else 0,
            "replay_bytes_after_stage": replay.used_bytes if replay is not None else 0,
            **training,
            **scores,
        })
        print(
            f"Stage {step}/{len(protocol.stages)}: {training['epochs_trained']} epochs "
            f"({training['stop_reason']}, selected epoch {training['selected_epoch']}), "
            f"mean loss {training['train_loss']:.4f}, {args.evaluate_on} Top-1 accuracy {scores['accuracy']:.2%}",
            flush=True,
        )

    separation = evaluate_separation(
        model, cache, protocol.validation_indices, evaluation_indices,
        protocol.class_to_column, device, args.batch_size, args.pair_count,
        pair_feature=getattr(args, "pair_feature", "cls"),
    )
    _save_checkpoint(output / "model.pt", model, run, seen_count)
    metrics = {
        "evaluation_split": args.evaluate_on,
        "stages": stage_metrics,
        "average_stage_accuracy": sum(stage["accuracy"] for stage in stage_metrics) / len(stage_metrics),
        "final_accuracy": stage_metrics[-1]["accuracy"],
        "old_class_forgetting": _forgetting(stage_metrics),
        "separation": separation,
    }
    metrics["elapsed_seconds"] = time.perf_counter() - start
    if events:
        _write_json(output / "correction_schedule.json", events)
    _write_json(output / "metrics.json", metrics)
    save_training_plots(output, metrics)
    print(f"Saved training plots to {output}", flush=True)
