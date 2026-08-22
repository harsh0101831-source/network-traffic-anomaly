import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
from app.database import get_history_counts

def generate_history_chart():
    counts = get_history_counts()
    fig, ax = plt.subplots(figsize=(7, 4))

    if counts:
        # sort by count, descending, so busiest attack types show first
        items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        labels = [k for k, _ in items]
        values = [v for _, v in items]
        colors = ["#2ecc71" if l == "normal" else "#e74c3c" for l in labels]
        ax.bar(labels, values, color=colors)
        ax.set_ylabel("Count")
        ax.set_title("Prediction history")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
    else:
        ax.text(0.5, 0.5, "No predictions yet", ha="center", va="center")
        ax.axis("off")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return buf