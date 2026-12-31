"""
Rejection and Review Post-Processing Layer for WasteScope Object Detection.

Empirically derived from:
- 321 COCO street lookalike images (432 false positive detections across car, truck, bus, motorcycle, bicycle, suitcase, chair)
- 978 TACO test split positive control images (1,225 true positive detections)

Hard Constraints Preserved:
- No retraining or model weights modification.
- No global confidence threshold increase.
- No new external data downloads.
- Default to NEEDS_REVIEW when empirical separation is absent.
"""
from typing import Tuple, Dict, Any

# Low-alarm classes: classes outside the top 3 lookalike culprits that demonstrated
# negligible false alarm rates on COCO street scenes (<= 0.05 FP / image).
# Low-alarm classes: pruned to only classes with empirical evidence of >=10 litter hits,
# >=5 distinct base photos, and >=50.0% pooled precision [hits / (hits + TACO BG + COCO FP)].
# Demoted to needs_review:
# - Styrofoam piece (pooled precision 40.0%: 14 hits / 35 total candidate detections)
# - Demoted for <10 hits or <5 photos: Aluminium foil (2 photos), Lid (5 hits, 1 photo),
#   Other litter (5 hits, 2 photos), Plastic container (4 hits, 2 photos), Pop tab (4 hits, 1 photo),
#   Straw (5 hits, 3 photos), and Cigarette, Other plastic, Paper, Unlabeled litter (0 hits/photos).
LOW_ALARM_CLASSES = {
    "Bottle",
    "Bottle cap",
    "Cup",
}

VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PERSON_CLASSES = {0: "person"}

def compute_containment(inner_box: list[float], outer_box: list[float]) -> float:
    """Computes fraction of inner_box contained inside outer_box."""
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter_area = iw * ih
    inner_area = max(1e-6, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return inter_area / inner_area

def center_in_box(inner_box: list[float], outer_box: list[float]) -> bool:
    """Checks if center point of inner_box lies inside outer_box."""
    cx = (inner_box[0] + inner_box[2]) / 2.0
    cy = (inner_box[1] + inner_box[3]) / 2.0
    return outer_box[0] <= cx <= outer_box[2] and outer_box[1] <= cy <= outer_box[3]

def classify_detection(
    class_name: str,
    confidence: float,
    box_xyxy: list[float],
    image_width: int,
    image_height: int
) -> Tuple[str, Dict[str, Any]]:
    """
    Classifies detection into: 'rejected', 'accepted', or 'needs_review'.

    Returns:
        (review_status, metrics_dict)
    """
    # 1. Compute geometry metrics
    x1, y1, x2, y2 = box_xyxy
    bw = max(0.0, float(x2 - x1))
    bh = max(0.0, float(y2 - y1))
    box_area = bw * bh
    img_area = float(max(1, image_width * image_height))
    area_ratio = box_area / img_area
    aspect_ratio = bw / bh if bh > 0 else 0.0

    metrics = {
        "area_ratio": round(area_ratio, 6),
        "aspect_ratio": round(aspect_ratio, 4),
        "box_width": round(bw, 2),
        "box_height": round(bh, 2),
        "review_reason": None
    }

    # 2. TIER 1 - REJECT / SAFETY ROUTING:
    # Small cans (area_ratio < 0.002) are routed to needs_review to protect genuine distant/small cans
    if class_name == "Can" and area_ratio < 0.002:
        metrics["review_reason"] = "small_can"
        return "needs_review", metrics

    # 3. TIER 2 - ACCEPT:
    # High confidence regions where true positive share was empirically shown >= 80% with >= 10 hits and >= 5 photos.
    if class_name == "Can" and confidence >= 0.85:
        return "accepted", metrics

    if class_name == "Plastic bag - wrapper" and confidence >= 0.85:
        return "accepted", metrics

    if class_name in LOW_ALARM_CLASSES and confidence >= 0.60:
        return "accepted", metrics

    # 4. TIER 3 - NEEDS_REVIEW:
    # Default for all remaining cases:
    # - Carton at ALL confidences (empirical FP share 50% even at conf >= 0.85)
    # - Low-confidence accept candidates or demoted low-evidence classes
    if class_name == "Carton":
        metrics["review_reason"] = "carton"
        return "needs_review", metrics

    metrics["review_reason"] = "low_conf_class"
    return "needs_review", metrics
