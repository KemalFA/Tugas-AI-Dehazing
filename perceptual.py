"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: perceptual.py
about: build the perceptual loss network (modernized for torchvision >= 0.13)
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import torch
import torch.nn.functional as F

try:
    from torchvision.models import VGG16_Weights, vgg16
    _HAS_WEIGHTS_ENUM = True
except ImportError:
    from torchvision.models import vgg16
    _HAS_WEIGHTS_ENUM = False


def build_vgg16_features():
    """Load pretrained VGG-16 feature layers up to relu3_3 with backward compatibility."""
    if _HAS_WEIGHTS_ENUM:
        model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    else:
        model = vgg16(pretrained=True)
    features = model.features[:16]
    for param in features.parameters():
        param.requires_grad = False
    features.eval()
    return features


# --- Perceptual loss network --- #
class LossNetwork(torch.nn.Module):
    def __init__(self, vgg_model=None):
        super(LossNetwork, self).__init__()
        if vgg_model is None:
            vgg_model = build_vgg16_features()
        else:
            for param in vgg_model.parameters():
                param.requires_grad = False
            vgg_model.eval()

        self.vgg_layers = vgg_model
        self.layer_name_mapping = {
            '3': "relu1_2",
            '8': "relu2_2",
            '15': "relu3_3"
        }

    def train(self, mode=True):
        """Keep frozen VGG feature extractor in eval mode at all times."""
        super(LossNetwork, self).train(False)
        return self

    def output_features(self, x):
        output = {}
        for name, module in self.vgg_layers._modules.items():
            x = module(x)
            if name in self.layer_name_mapping:
                output[self.layer_name_mapping[name]] = x
        return list(output.values())

    def forward(self, dehaze, gt):
        # Compute VGG perceptual features in float32 for numerical stability under AMP
        dehaze_fp32 = dehaze.float()
        gt_fp32 = gt.float()

        dehaze_features = self.output_features(dehaze_fp32)
        with torch.no_grad():
            gt_features = self.output_features(gt_fp32)

        loss = [
            F.mse_loss(dehaze_feature, gt_feature)
            for dehaze_feature, gt_feature in zip(dehaze_features, gt_features)
        ]
        return sum(loss) / len(loss)
