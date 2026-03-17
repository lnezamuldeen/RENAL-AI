from ultralytics import YOLO
import numpy as np
import cv2


# models

MODEL_PATHS = [
    "../models/4FExL.pt",
    "../models/FPRbl.pt",
    "../models/GSch.pt",
    "../models/GSch+4FExL.pt",
    "../models/yolo_plain.pt"
]

IMAGE_PATH = "../test3.JPEG"

# Lower confidence so small/weak detections are not discarded
CONF_THRESHOLD = 0.05

# Overlap threshold for clustering same-class OBB detections
IOU_THRESHOLD = 0.50

# Keep even single-model detections first; increase to 2 later if needed
MIN_VOTES = 1

IMG_SIZE = 1024

CLASS_NAMES = {
    0: "GBM",
    1: "Mesangial_folds",
    2: "Mesangium_deposit",
    3: "Normal_podocytes",
    4: "Podocytopathy",
    5: "Subepethelial_deposit",
}



def calculate_iou_rotated(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute rotated IoU for two OBB polygons.
    box1, box2: shape (4, 2)
    """
    box1 = box1.astype(np.float32).reshape(4, 2)
    box2 = box2.astype(np.float32).reshape(4, 2)

    rect1 = cv2.minAreaRect(box1)
    rect2 = cv2.minAreaRect(box2)

    inter = cv2.rotatedRectangleIntersection(rect1, rect2)
    inter_pts = inter[1]

    if inter_pts is None or len(inter_pts) == 0:
        return 0.0

    inter_pts = cv2.convexHull(inter_pts, returnPoints=True)
    inter_area = cv2.contourArea(inter_pts)

    area1 = rect1[1][0] * rect1[1][1]
    area2 = rect2[1][0] * rect2[1][1]

    union = area1 + area2 - inter_area
    if union <= 1e-6:
        return 0.0

    return float(inter_area / union)



# MODEL PREDICTIONS

def collect_predictions(models, image_path, conf_threshold=0.05, imgsz=1024):
    """
    Run all models on one image and collect OBB predictions.
    Returns a list of dicts:
        {
            "box": np.ndarray shape (4, 2),
            "score": float,
            "class_id": int,
            "model_idx": int
        }
    """
    all_predictions = []

    for model_idx, model in enumerate(models):
        results = model.predict(
            image_path,
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False
        )

        for r in results:
            if r.obb is None:
                continue

            boxes = r.obb.xyxyxyxy.cpu().numpy()   # (N, 4, 2)
            scores = r.obb.conf.cpu().numpy()
            class_ids = r.obb.cls.cpu().numpy().astype(int)

            for box, score, class_id in zip(boxes, scores, class_ids):
                all_predictions.append({
                    "box": box.astype(np.float32),
                    "score": float(score),
                    "class_id": int(class_id),
                    "model_idx": int(model_idx),
                })

    return all_predictions


# CLUSTER + MERGE

def cluster_predictions(predictions, iou_threshold=0.5):
    """
    Group overlapping detections of the same class into clusters.
    """
    predictions = sorted(predictions, key=lambda x: x["score"], reverse=True)
    clusters = []

    for pred in predictions:
        matched_cluster = None

        for cluster in clusters:
            if cluster["class_id"] != pred["class_id"]:
                continue

            rep_box = cluster["representative"]["box"]
            iou = calculate_iou_rotated(rep_box, pred["box"])

            if iou >= iou_threshold:
                matched_cluster = cluster
                break

        if matched_cluster is None:
            clusters.append({
                "class_id": pred["class_id"],
                "members": [pred],
                "representative": pred,
            })
        else:
            matched_cluster["members"].append(pred)

            # Keep highest-score prediction as representative
            if pred["score"] > matched_cluster["representative"]["score"]:
                matched_cluster["representative"] = pred

    return clusters


def merge_cluster(cluster, total_models):
    """
    Merge one cluster into a final detection.

    Important fix:
    Instead of averaging polygon corners, keep the highest-confidence box.
    This avoids the fused box becoming too small or distorted.
    """
    members = cluster["members"]
    class_id = cluster["class_id"]

    scores = np.array([m["score"] for m in members], dtype=np.float32)
    best_idx = int(np.argmax(scores))
    best_member = members[best_idx]

    fused_box = best_member["box"].copy()

    model_indices = sorted(set(m["model_idx"] for m in members))
    model_votes = len(model_indices)

    # Score rewards both confidence and agreement
    fused_score = float(scores.mean() * (model_votes / float(total_models)))

    return {
        "box": fused_box,
        "score": fused_score,
        "class_id": class_id,
        "votes": model_votes,
        "num_members": len(members),
        "model_indices": model_indices,
        "best_model_idx": int(best_member["model_idx"]),
        "best_model_score": float(best_member["score"]),
    }


def ensemble_obb_predictions(
    models,
    image_path,
    conf_threshold=0.05,
    iou_threshold=0.5,
    min_votes=1,
    imgsz=1024
):
    """
    Full ensemble pipeline:
    1. collect predictions from all models
    2. cluster same-class overlapping boxes
    3. merge each cluster
    4. keep only predictions with enough model votes
    """
    all_predictions = collect_predictions(
        models=models,
        image_path=image_path,
        conf_threshold=conf_threshold,
        imgsz=imgsz
    )

    clusters = cluster_predictions(all_predictions, iou_threshold=iou_threshold)

    fused_predictions = []
    for cluster in clusters:
        fused = merge_cluster(cluster, total_models=len(models))
        if fused["votes"] >= min_votes:
            fused_predictions.append(fused)

    fused_predictions = sorted(fused_predictions, key=lambda x: x["score"], reverse=True)
    return fused_predictions


# VISUALIZATION

def draw_predictions(image, predictions, class_names):
    rng = np.random.default_rng(123)
    color_map = {
        class_id: tuple(int(v) for v in rng.integers(0, 255, size=3))
        for class_id in class_names
    }

    for pred in predictions:
        box = pred["box"].astype(np.int32)
        class_id = pred["class_id"]
        score = pred["score"]
        votes = pred["votes"]

        color = color_map.get(class_id, (0, 255, 0))
        pts = box.reshape((-1, 1, 2))

        cv2.polylines(image, [pts], True, color, 2)

        centroid = np.mean(box, axis=0).astype(int)
        label = f"{class_names.get(class_id, class_id)} {score:.2f} v{votes}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x, y = int(centroid[0]), int(centroid[1])

        cv2.rectangle(image, (x, y), (x + tw + 4, y - th - 4), color, -1)
        cv2.putText(
            image,
            label,
            (x + 2, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    return image



# MAIN

def main():
    models = [YOLO(path) for path in MODEL_PATHS]

    fused_predictions = ensemble_obb_predictions(
        models=models,
        image_path=IMAGE_PATH,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD,
        min_votes=MIN_VOTES,
        imgsz=IMG_SIZE
    )

    print(f"Final ensembled detections: {len(fused_predictions)}")
    for i, pred in enumerate(fused_predictions, start=1):
        print(
            f"{i:03d} | class={CLASS_NAMES.get(pred['class_id'], pred['class_id'])} "
            f"| score={pred['score']:.3f} | votes={pred['votes']} "
            f"| best_model={pred['best_model_idx']} | models={pred['model_indices']}"
        )

    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    image = draw_predictions(image, fused_predictions, CLASS_NAMES)

    cv2.imshow("YOLO OBB Ensemble", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()