"""Render the training metrics as PNG figures without a display server."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


BLUE = "#2457A6"
GRID = "#DFE5ED"


def _new_chart(title: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(10, 4.6), dpi=180, layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=16, fontweight="bold")
    axes = figure.subplots()
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color=GRID)
    return figure, axes


def _stage_ticks(stages: list[dict]) -> list[dict]:
    stride = (len(stages) + 11) // 12
    return stages[::-stride][::-1]


def _format_epoch_axis(axes: Axes, stages: list[dict]) -> None:
    offset = 0
    centers = []
    for stage in stages:
        last_epoch = offset + len(stage["epoch_train_losses"])
        if offset:
            axes.axvline(offset + 0.5, color=GRID, linestyle="--", linewidth=1)
        centers.append((offset + 1 + last_epoch) / 2)
        offset = last_epoch
    tick_stages = _stage_ticks(stages)
    stage_axis = axes.secondary_xaxis("top")
    stage_axis.set_xticks([centers[stage["stage"] - 1] for stage in tick_stages])
    stage_axis.set_xticklabels([f"S{stage['stage']}" for stage in tick_stages])
    stage_axis.spines["top"].set_visible(False)
    stage_axis.tick_params(length=0, labelcolor="#4D596A")
    axes.set(xlabel="Cumulative epoch (S = stage)", xlim=(0.5, offset + 0.5))
    axes.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))


def _plot_loss(output: Path, stages: list[dict]) -> None:
    figure, axes = _new_chart("Training loss")
    if all("epoch_train_losses" in stage for stage in stages):
        offset = 0
        for stage in stages:
            losses = stage["epoch_train_losses"]
            last_epoch = offset + len(losses)
            axes.plot(range(offset + 1, last_epoch + 1), losses, color=BLUE, marker=".", linewidth=1.8)
            offset = last_epoch
        _format_epoch_axis(axes, stages)
    else:
        axes.plot(
            [stage["stage"] for stage in stages],
            [stage["train_loss"] for stage in stages],
            color=BLUE, marker="o", linewidth=1.8,
        )
        axes.set_xticks([stage["stage"] for stage in _stage_ticks(stages)])
        axes.set_xlabel("Stage (loss averaged across epochs)")
    axes.set_ylabel("Mean training loss" if any("epoch_separation" in stage for stage in stages)
                    else "Mean training cross-entropy")
    figure.savefig(output / "training_loss.png")


def _plot_accuracy(output: Path, metrics: dict) -> None:
    split = metrics["evaluation_split"].capitalize()
    figure, axes = _new_chart(f"{split} Top-1 accuracy by stage")
    stages = metrics["stages"]
    stage_numbers = [stage["stage"] for stage in stages]
    lowest_accuracy = 1.0
    for key, label, color, marker, linestyle in (
        ("accuracy", "All seen classes", BLUE, "o", "-"),
        ("old_accuracy", "Old classes", "#B2531B", "s", "--"),
        ("new_accuracy", "New classes", "#13736A", "^", ":"),
    ):
        values = [stage[key] for stage in stages]
        observed = [value for value in values if value is not None]
        if observed:
            lowest_accuracy = min(lowest_accuracy, min(observed))
            axes.plot(stage_numbers, values, label=label, color=color, marker=marker, linestyle=linestyle)

    tick_stages = _stage_ticks(stages)
    axes.set_xticks([stage["stage"] for stage in tick_stages])
    axes.set_xticklabels([f"{stage['stage']}\n({stage['seen_classes']})" for stage in tick_stages])
    # Leave space around the data points, including exact 0% and 100% values.
    bottom_tick = int(max(0, lowest_accuracy - 0.05) * 10) / 10
    axes.set(xlabel="Stage (seen classes)", ylabel="Top-1 accuracy", ylim=(bottom_tick - 0.02, 1.02))
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    summary = [f"Final {metrics['final_accuracy']:.1%}", f"Stage average {metrics['average_stage_accuracy']:.1%}"]
    forgetting = metrics["old_class_forgetting"]
    if forgetting is not None:
        summary.append(f"Final old-class forgetting {forgetting * 100:.1f} pp")
    axes.set_title("   |   ".join(summary), fontsize=10, color="#4D596A", pad=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    figure.savefig(output / "stage_accuracy.png")


def _plot_allocation(output: Path, stages: list[dict], history: list[dict]) -> None:
    figure, axes = _new_chart("Training sample allocation")
    new_share = [
        step["new_train_draws"] / (step["new_train_draws"] + step["replay_train_draws"])
        for step in history
    ]
    epochs = range(1, len(history) + 1)
    axes.bar(epochs, new_share, width=1, label="New classes", color=BLUE)
    axes.bar(epochs, [1 - share for share in new_share], bottom=new_share, width=1,
             label="Old classes (replay)", color="#13736A")
    _format_epoch_axis(axes, stages)
    axes.set(ylabel="Share of training draws", ylim=(0, 1))
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    figure.savefig(output / "training_allocation.png")


def save_training_plots(output: Path, metrics: dict) -> None:
    """Plot training and evaluation metrics, including metrics from older runs."""
    stages = metrics["stages"]
    _plot_loss(output, stages)
    _plot_accuracy(output, metrics)
    history = [step for stage in stages for step in stage.get("epoch_history", [])]
    if history and "class_train_draws" in history[0]:
        _plot_allocation(output, stages, history)
