import matplotlib.pyplot as plt

experiments = [
    "Family\nSkew",
    "Method\nUnbalanced",
    "Method\nBalanced"
]

accuracy = [92.68, 73.88, 92.39]
f1 = [87.46, 0.00, 87.24]
auc = [96.25, 48.99, 96.10]

metrics = {
    "accuracy": accuracy,
    "f1": f1,
    "auc": auc
}

for metric, values in metrics.items():
    plt.figure(figsize=(8, 5))
    plt.bar(experiments, values)
    plt.ylabel(metric.upper())
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(f"figures/{metric}.png")
    plt.close()

print("Graphs saved to figures/")