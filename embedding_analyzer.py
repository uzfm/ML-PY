from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity


class EmbeddingAnalyzer:
    def __init__(self, embedding_model, class_names=None):
        self.embedding_model = embedding_model
        self.class_names = list(class_names or [])
        self.last_images = None
        self.last_labels = None
        self.last_embeddings = None

    def compute_embeddings(self, images: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
        embeddings = self.embedding_model.predict(images, verbose=0)
        self.last_images = images
        self.last_labels = labels
        self.last_embeddings = embeddings
        return embeddings

    def compute_embeddings_from_dataset(self, dataset) -> np.ndarray:
        embedding_batches = []
        label_batches = []
        for images, labels in dataset:
            embedding_batches.append(
                np.asarray(self.embedding_model(images, training=False))
            )
            labels_array = np.asarray(labels)
            if labels_array.ndim > 1:
                labels_array = np.argmax(labels_array, axis=1)
            label_batches.append(labels_array.astype(np.int64))
        if not embedding_batches:
            raise ValueError("The embedding dataset is empty.")
        self.last_images = None
        self.last_embeddings = np.concatenate(embedding_batches, axis=0)
        self.last_labels = np.concatenate(label_batches, axis=0)
        return self.last_embeddings

    def _ensure_data(self):
        if self.last_embeddings is None or self.last_labels is None:
            raise RuntimeError("No cached embeddings. Call compute_embeddings first.")

    def _label_name(self, label_idx: int) -> str:
        if 0 <= label_idx < len(self.class_names):
            return str(self.class_names[label_idx])
        return f"Class_{label_idx}"

    def analyze_embedding_distribution(self, save_path: str | None = None):
        self._ensure_data()
        embeddings = self.last_embeddings
        labels = np.asarray(self.last_labels)
        if embeddings.shape[1] > 2 and len(embeddings) >= 3:
            perplexity = max(2, min(30, len(embeddings) - 1))
            points = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(embeddings)
        else:
            points = embeddings[:, :2] if embeddings.shape[1] >= 2 else np.c_[np.arange(len(embeddings)), embeddings[:, 0]]

        plt.figure(figsize=(12, 8))
        unique_labels = sorted(set(labels.tolist()))
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_labels), 1)))
        for idx, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(points[mask, 0], points[mask, 1], s=18, alpha=0.75, color=colors[idx], label=self._label_name(int(label)))
        plt.title("Independent test — embedding distribution")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.legend(loc="best", fontsize=8)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=240, bbox_inches="tight")
        plt.close()
        return {"points": points.tolist()}

    def compute_class_centers(self):
        self._ensure_data()
        embeddings = np.asarray(self.last_embeddings)
        labels = np.asarray(self.last_labels)
        centers = {}
        class_stats = {}
        inter_distances = {}
        unique_labels = sorted(set(labels.tolist()))
        for label in unique_labels:
            mask = labels == label
            cls_embeddings = embeddings[mask]
            if not len(cls_embeddings):
                continue
            center = cls_embeddings.mean(axis=0)
            centers[int(label)] = center
            dists = np.linalg.norm(cls_embeddings - center, axis=1)
            class_stats[int(label)] = {
                "count": int(mask.sum()),
                "mean_intra_distance": float(dists.mean()) if len(dists) else 0.0,
                "std_intra_distance": float(dists.std()) if len(dists) else 0.0,
            }
        for a, b in combinations(sorted(centers.keys()), 2):
            inter_distances[(a, b)] = float(np.linalg.norm(centers[a] - centers[b]))
        return centers, class_stats, inter_distances

    def analyze_clustering_quality(self):
        self._ensure_data()
        embeddings = np.asarray(self.last_embeddings)
        labels = np.asarray(self.last_labels)
        metrics = {}
        if len(np.unique(labels)) > 1 and len(embeddings) > len(np.unique(labels)):
            try:
                metrics["silhouette_true_labels"] = float(silhouette_score(embeddings, labels))
            except Exception:
                pass
        return metrics

    def create_similarity_heatmap(self, max_samples: int = 100, save_path: str | None = None):
        self._ensure_data()
        embeddings = np.asarray(self.last_embeddings)
        labels = np.asarray(self.last_labels)
        limit = min(max_samples, len(embeddings))
        subset = embeddings[:limit]
        subset_labels = labels[:limit]
        if len(subset) == 0:
            return
        sim = cosine_similarity(subset)
        plt.figure(figsize=(12, 10))
        plt.imshow(sim, cmap="viridis", aspect="auto")
        plt.colorbar(label="Cosine similarity")
        plt.title("Independent test — sample similarity")
        plt.xlabel("Sample")
        plt.ylabel("Sample")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=240, bbox_inches="tight")
        plt.close()

        # class summary heatmap
        class_ids = sorted(set(subset_labels.tolist()))
        if len(class_ids) > 1:
            matrix = np.zeros((len(class_ids), len(class_ids)), dtype=np.float32)
            for i, a in enumerate(class_ids):
                for j, b in enumerate(class_ids):
                    mask_a = subset_labels == a
                    mask_b = subset_labels == b
                    if mask_a.any() and mask_b.any():
                        matrix[i, j] = float(cosine_similarity(subset[mask_a].mean(axis=0, keepdims=True), subset[mask_b].mean(axis=0, keepdims=True))[0, 0])
            heat_path = None
            if save_path:
                heat_path = str(Path(save_path).with_name("class_similarity_heatmap.png"))
            plt.figure(figsize=(10, 8))
            plt.imshow(matrix, cmap="magma", vmin=-1, vmax=1)
            plt.colorbar(label="Class similarity")
            plt.xticks(range(len(class_ids)), [self._label_name(int(c)) for c in class_ids], rotation=45, ha="right")
            plt.yticks(range(len(class_ids)), [self._label_name(int(c)) for c in class_ids])
            plt.title("Independent test — class similarity")
            plt.tight_layout()
            if heat_path:
                plt.savefig(heat_path, dpi=240, bbox_inches="tight")
            plt.close()

    def generate_comprehensive_report(self, report_dir: str):
        report_path = Path(report_dir)
        report_path.mkdir(parents=True, exist_ok=True)
        if self.last_embeddings is None or self.last_labels is None:
            raise RuntimeError("No data available for report generation")

        self.analyze_embedding_distribution(save_path=str(report_path / "embedding_distribution.png"))
        centers, class_stats, inter_distances = self.compute_class_centers()
        self._save_class_plots(report_path, class_stats, inter_distances)
        self.create_similarity_heatmap(save_path=str(report_path / "similarity_heatmap.png"))
        self._save_summary_text(report_path, class_stats, inter_distances)

    def _save_class_plots(self, report_path: Path, class_stats: dict, inter_distances: dict):
        if class_stats:
            labels = [self._label_name(k) for k in class_stats.keys()]
            counts = [v["count"] for v in class_stats.values()]
            intra = [v["mean_intra_distance"] for v in class_stats.values()]

            plt.figure(figsize=(12, 5))
            plt.bar(labels, counts, color="#4cc9f0")
            plt.xticks(rotation=45, ha="right")
            plt.title("Independent test — images per class")
            plt.tight_layout()
            plt.savefig(report_path / "class_counts.png", dpi=240, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(12, 5))
            plt.bar(labels, intra, color="#22c55e")
            plt.xticks(rotation=45, ha="right")
            plt.title("Independent test — mean intra-class distance")
            plt.tight_layout()
            plt.savefig(report_path / "class_intra_distance.png", dpi=240, bbox_inches="tight")
            plt.close()

        if inter_distances:
            keys = list(inter_distances.keys())
            size = len({x for pair in keys for x in pair})
            if size > 1:
                class_ids = sorted({x for pair in keys for x in pair})
                matrix = np.zeros((len(class_ids), len(class_ids)), dtype=np.float32)
                for i, a in enumerate(class_ids):
                    for j, b in enumerate(class_ids):
                        if a == b:
                            matrix[i, j] = 0.0
                        else:
                            key = (a, b) if (a, b) in inter_distances else (b, a)
                            matrix[i, j] = inter_distances.get(key, 0.0)
                plt.figure(figsize=(10, 8))
                plt.imshow(matrix, cmap="plasma")
                plt.colorbar(label="Distance")
                plt.xticks(range(len(class_ids)), [self._label_name(int(c)) for c in class_ids], rotation=45, ha="right")
                plt.yticks(range(len(class_ids)), [self._label_name(int(c)) for c in class_ids])
                plt.title("Independent test — inter-class distance")
                plt.tight_layout()
                plt.savefig(report_path / "inter_class_distance.png", dpi=240, bbox_inches="tight")
                plt.close()

    def cleanup_root_duplicates(self, root_dir: str):
        root = Path(root_dir)
        for name in [
            "embedding_distribution.png",
            "similarity_heatmap.png",
            "class_similarity_heatmap.png",
            "class_counts.png",
            "class_intra_distance.png",
            "inter_class_distance.png",
            "summary.txt",
        ]:
            target = root / name
            if target.exists():
                try:
                    target.unlink()
                except Exception:
                    pass

    def _save_summary_text(self, report_path: Path, class_stats: dict, inter_distances: dict):
        lines = []
        lines.append("Class summary\n")
        for class_id, stats in class_stats.items():
            lines.append(
                f"{self._label_name(class_id)}: count={stats['count']}, intra_mean={stats['mean_intra_distance']:.4f}, intra_std={stats['std_intra_distance']:.4f}\n"
            )
        lines.append("\nInter-class distances\n")
        for (a, b), dist in inter_distances.items():
            lines.append(f"{self._label_name(a)} <-> {self._label_name(b)}: {dist:.4f}\n")
        (report_path / "summary.txt").write_text("".join(lines), encoding="utf-8")
