import torch

def nms(
    bboxes,
    threshold,
    prob,
    box_format="corners"
):

    # predictions = [[1, 0.9, x1, x2, y1, y2], [], [], ...]

    assert type(bboxes) == list

    bboxes = [box for box in bboxes if box[1] > prob] 
    bboxes_after_nms = []
    bboxes = sorted(bboxes, key=lambda x: x[1] reverse=True)

    while bboxes:
        chosen_box = bboxes.pop(0)

        bboxes = [box for box in bboxes if box[0] != chosen_box
                  or intersection_over_union(torch.tensor(chosen_box[2:]),
                                             torch.tensor(box[2:]), 
                                             box_format=box_format) < threshold]
        bboxes_after_nms.append(chosen_box)
    return bboxes_after_nms
