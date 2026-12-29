"""Frozen COCO MobileNetV3 features, trainable SSDLite class and box heads."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou

from .data import LABELS

SIZE = 320
SCALES = {
    "baseline": [.20, .35, .50, .65, .80, .95, 1.],
    "small": [.06, .20, .50, .65, .80, .95, 1.],
}
ACTIVE = 7  # RealWaste indices 0..6 have TACO examples.


def build(pretrained=True):
    net = ssdlite320_mobilenet_v3_large(weights="DEFAULT" if pretrained else None,
                                        weights_backbone=None)
    net.backbone.eval().requires_grad_(False)
    classifier = net.head.classification_head
    classifier.num_columns = ACTIVE + 1  # background plus observed classes
    for block in classifier.module_list:
        layer = nn.Conv2d(block[1].in_channels, 6 * classifier.num_columns, 1)
        nn.init.normal_(layer.weight, std=.03)
        nn.init.zeros_(layer.bias)
        block[1] = layer
    return net


@torch.no_grad()
def anchors_for(name):
    shapes = (20, 10, 5, 3, 2, 1)
    generator = DefaultBoxGenerator([[2, 3] for _ in shapes], scales=SCALES[name])
    batch = ImageList(torch.zeros(1, 3, SIZE, SIZE), [(SIZE, SIZE)])
    return generator(batch, [torch.zeros(1, 1, n, n) for n in shapes])[0] / SIZE


def targets(net, anchors, objects):
    records = torch.tensor(objects, dtype=torch.float32)
    boxes = records[:, 1:]
    idx = net.proposal_matcher(box_iou(boxes, anchors))
    positive = idx >= 0
    labels = torch.zeros(len(anchors), dtype=torch.long)
    labels[positive] = records[idx[positive], 0].long() + 1
    offsets = torch.zeros_like(anchors)
    offsets[positive] = net.box_coder.encode_single(boxes[idx[positive]], anchors[positive])
    return labels, offsets


def loss_for(out, labels, offsets):
    """SSD cross entropy with 3 hardest negatives per positive, and Smooth L1 offsets."""
    logits = out["cls_logits"]
    pos = labels > 0
    n = pos.sum(1, keepdim=True)
    errors = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    # Hard-negative selection is outside the gradient. Avoid variable-size GPU indexing.
    order = errors.detach().masked_fill(pos, -1).argsort(1, descending=True)
    ranks = torch.arange(order.shape[1], device=order.device).expand_as(order)
    negatives = torch.zeros_like(order).scatter_(1, order, ranks) < 3 * n
    cls = (errors * (pos | negatives)).sum()
    loc = F.smooth_l1_loss(out["bbox_regression"], offsets, reduction="none").sum(2)
    return (cls + (loc * pos).sum()) / n.sum().clamp_min(1)


def decode(out, anchors):
    # Inverse of Torchvision BoxCoder weights (10, 10, 5, 5).
    delta = out["bbox_regression"]
    size = anchors[:, 2:] - anchors[:, :2]
    center = anchors[:, :2] + size * .5 + delta[:, :, :2] * .1 * size
    half = .5 * size * (delta[:, :, 2:] * .2).clamp(max=4.13516656).exp()
    boxes = torch.cat([center - half, center + half], dim=2).clamp(0, 1)
    probs = out["cls_logits"].softmax(dim=-1)[:, :, 1:]
    return boxes, F.pad(probs, (0, len(LABELS) - ACTIVE))


class Detector(nn.Module):
    def __init__(self, model, name):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.register_buffer("anchors", anchors_for(name))

    def forward(self, images):
        features = list(self.backbone(images * 2 - 1).values())
        return decode(self.head(features), self.anchors)
