"""Select k on validation, then re-score every fixed-width checkpoint on test."""
import numpy as np
import torch

from run_sparsity import ANCHORS, RATES, SEEDS, WIDTH, active, arguments, location
from run_cls import BATCH, METRICS, FeatureCache, digest, read, write
from run_correction import BirdClassifier, make_protocol
from scn_cp.metrics import evaluate_separation
from summarize_baselines import extract, means
from summarize_correction import on_pairs


def load(path, cache, protocol, seed, rate):
    cfg = read(path / "run.json")
    ck = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    args = cfg["arguments"]
    expected = dict(seed=seed, base_classes=200, replay=False, adaptive_sampling=False,
                    adaptive_stopping=False, validation_fraction=.2, epochs=10, batch_size=BATCH,
                    lr=.0003, separation_weight=0, correction="off", discrimination="off",
                    spike_steps=0, pair_refinement=None, pair_count=25)
    model_args = dict(num_classes=200, feature_dim=768, local_queries=4, descriptor_dim=128,
                      dg_width=WIDTH, dg=rate != 100, active_fraction=.1 if rate == 100 else rate/100)
    splits = {name: digest(np.column_stack([cache.image_ids[rows], cache.labels[rows]]))
              for name, rows in (("train", protocol.train_indices), ("validation", protocol.validation_indices),
                                 ("test", protocol.test_indices))}
    if (any(args.get(k) != v for k, v in expected.items()) or cfg["model_args"] != model_args
            or cfg["split_sha256"] != splits or cfg["class_order"] != protocol.class_order.tolist()
            or cfg["encoder_cache"] != cache.metadata or cfg["active_units"] != active(rate)
            or cfg["device"] != "cpu" or cfg["torch_version"] != str(torch.__version__)
            or cfg["optimizer"]["name"] != "AdamW" or cfg["optimizer"]["weight_decay"] != .01
            or any(ck[k] != cfg[k] for k in ("model_args", "class_order", "encoder_cache"))):
        raise ValueError(f"Unmatched run at {path}")
    model = BirdClassifier(**model_args)
    model.load_state_dict(ck["model_state_dict"])
    if sum(p.numel() for p in model.parameters()) != cfg["trainable_parameters"] or cfg["trainable_parameters"] != 1822592:
        raise ValueError(f"Parameter mismatch at {path}")
    return model.eval()


@torch.inference_mode()
def score(model, cache, protocol, split):
    rows = getattr(protocol, split + "_indices")
    columns = protocol.class_to_column
    labels = cache.labels[rows]
    blocks = []
    for i in range(0, len(rows), BATCH):
        z = model.encode(cache.read(rows[i:i+BATCH]))
        if not torch.all(torch.count_nonzero(z, dim=1) == model.active_units):
            raise ValueError("Unexpected support size")
        blocks.append(model.classify(z))
    logits = torch.cat(blocks).numpy()
    sep = evaluate_separation(model, cache, protocol.validation_indices, rows, columns,
                              torch.device("cpu"), BATCH, 25)
    pairs = [p["class_ids"] for p in sep["pairs"]]
    stats = means(list(on_pairs(logits, columns, labels, pairs).values()))
    scores = dict(top1=float((logits.argmax(1) == columns[labels]).mean()), binary=stats["binary_error"],
                  confusion=stats["confusion"], auc=stats["auc"], gap=sep["cosine_gap"])
    np.testing.assert_allclose([scores[k] for k in ("binary", "confusion", "auc")],
                               [sep[k] for k in ("pairwise_error_rate", "cross_species_confusion_rate", "pairwise_auc")],
                               rtol=0, atol=1e-12)
    return scores, sep


def check_saved(path, split, scores, sep):
    run, metrics = read(path / "run.json"), read(path / "metrics.json")
    ref = extract(run, metrics)
    if (metrics["evaluation_split"] != split or len(metrics["stages"]) != 1
            or ref["steps"] != 1500 or ref["new_draws"] != 47940 or ref["replay_bytes"] != 0
            or [p["class_ids"] for p in sep["pairs"]] != [p["class_ids"] for p in metrics["separation"]["pairs"]]):
        raise ValueError(f"Training or evaluation protocol mismatch at {path}")
    np.testing.assert_allclose([scores[k] for k in METRICS], [ref[k] for k in METRICS], rtol=0, atol=1e-10)


def winners(rows):
    # Keep all ties; validation has only six examples per species.
    result = {}
    for k, best in (("binary", min), ("top1", max), ("confusion", min), ("auc", max)):
        value = best(row[k] for row in rows.values())
        result[k] = [active(r) for r, row in rows.items() if abs(row[k]-value) < 1e-12]
    return result


def aggregate(records):
    avg = {r: means([records[s][r] for s in SEEDS]) for r in RATES}
    contrasts = {}
    for ref in (10, 100):
        contrasts[ref] = {}
        for r in RATES:
            diff = {s: {k: records[s][r][k]-records[s][ref][k] for k in METRICS} for s in SEEDS}
            contrasts[ref][r] = dict(by_seed=diff, mean=means(list(diff.values())))
    return dict(records=records, means=avg, best_k=winners(avg),
                best_k_by_seed={s: winners(records[s]) for s in SEEDS}, differences_from_percent=contrasts)


def main():
    args = arguments().parse_args()
    cache = FeatureCache(args.cache)
    protocols = {s: make_protocol(cache.labels, cache.is_train, 200, 10, .2, s) for s in SEEDS}
    paths = {s: {r: location(args, s, r) for r in RATES} for s in SEEDS}
    models = {s: {r: load(paths[s][r], cache, protocols[s], s, r) for r in RATES} for s in SEEDS}
    report = dict(width=WIDTH, active={r: active(r) for r in RATES}, parameters=1822592,
                  steps=1500, draws=47940, primary="validation binary error (minimize)",
                  sources={s: {r: str(v) for r, v in paths[s].items()} for s in SEEDS})
    for split in ("validation", "test"):
        records = {}
        for s in SEEDS:
            records[s] = {}
            for r in RATES:
                scores, sep = score(models[s][r], cache, protocols[s], split)
                if split == ("test" if r in ANCHORS else "validation"):
                    check_saved(paths[s][r], split, scores, sep)
                dest = args.output / "evaluation" / f"seed-{s}" / f"k-{active(r)}"
                dest.mkdir(parents=True, exist_ok=True)
                write(dest / f"{split}.json", dict(scores=scores, separation=sep))
                records[s][r] = scores
        report[split] = aggregate(records)
        print(split, report[split]["best_k"], flush=True)
        if split == "validation":
            write(args.output / "selection.json", report)
    write(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
