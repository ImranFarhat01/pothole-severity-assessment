"""Training for a detector that learns cracks too, but is judged on potholes only."""
from ultralytics.models.yolo.detect import DetectionTrainer


class PotholeTrainer(DetectionTrainer):
    """Keeps the epoch with the best pothole score. The default averages all classes."""

    def validate(self):
        before = self.best_fitness
        metrics, fitness = super().validate()
        if metrics is None:
            return metrics, fitness
        box = self.validator.metrics.box
        fitness = float(box.maps[0])  # class 0 is pothole, AP50-95 as in the other models
        self.best_fitness = fitness if before is None else max(before, fitness)
        ap50 = dict(zip(box.ap_class_index, box.ap50)).get(0, 0.0)
        print(f"      potholes only: mAP50 {ap50:.3f}, mAP50-95 {fitness:.3f}, best mAP50-95 so far {self.best_fitness:.3f}")
        return metrics, fitness
