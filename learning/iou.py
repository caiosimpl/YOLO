import torch

def intersection_over_union(boxes_preds, boxes_labels, box_format="midpoint"):
    
    if box_format == "midpoint":
        box1_x1 = boxes_preds[..., 0:1] - boxes_preds[..., 2:3] /2
        box1_y1 = boxes_preds[..., 1:2] - boxes_preds[..., 3:4] /2
        box1_x2 = boxes_preds[..., 0:1] + boxes_preds[..., 2:3] /2
        box1_y2 = boxes_preds[..., 1:2] + boxes_preds[..., 3:4] /2
        box2_x1 = boxes_labels[..., 0:1] - boxes_labels[..., 2:3] /2
        box2_y1 = boxes_labels[..., 1:2] - boxes_labels[..., 3:4] /2
        box2_x2 = boxes_labels[..., 0:1] + boxes_labels[..., 2:3] /2
        box2_y2 = boxes_labels[..., 1:2] + boxes_labels[..., 3:4] /2
    
    if box_format == "corners": 
        box1_x1 = boxes_preds[..., 0:1]
        box1_y1 = boxes_preds[..., 1:2]
        box1_x2 = boxes_preds[..., 2:3]
        box1_y2 = boxes_preds[..., 3:4]
        box2_x1 = boxes_labels[..., 0:1]
        box2_y1 = boxes_labels[..., 1:2]
        box2_x2 = boxes_labels[..., 2:3]
        box2_y2 = boxes_labels[..., 3:4]

    x1 = torch.max(box1_x1, box2_x1)
    y1 = torch.max(box1_y1, box2_y1)
    x2 = torch.min(box1_x2, box2_x2)
    y2 = torch.min(box1_y2, box2_y2)

    intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    box1_area = abs((box1_x2 - box1_x1) * (box1_y2 - box1_y1))
    box2_area = abs((box2_x2 - box2_x1) * (box2_y2 - box2_y1))

    print("box1_x1:", box1_x1)
    print("box1_y1:", box1_y1)
    print("box1_x2:", box1_x2)
    print("box1_y2:", box1_y2)
    print("box2_x1:", box2_x1)
    print("box2_y1:", box2_y1)
    print("box2_x2:", box2_x2)
    print("box2_y2:", box2_y2)
    print("x1 (max x1):", x1)
    print("y1 (max y1):", y1)
    print("x2 (min x2):", x2)
    print("y2 (min y2):", y2)
    print("intersection:", intersection)
    print("box1_area:", box1_area)
    print("box2_area:", box2_area)

    return intersection / (box1_area + box2_area - intersection + 1e-6)

