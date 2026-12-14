"""B0 only: frozen ResNet50, BD F1--F4 and global/local TC F3--F5."""
import torch
import torch.nn as nn
from torchvision import models

B0_CONFIG = {
    'model': 'B0_rank010', 'backbone': 'ResNet50_ImageNet',
    'bd_stages': [1, 2, 3, 4], 'tc_stages': [3, 4, 5],
    'topk': 5, 'heads': 4, 'reduction': 16,
    'fusion': 'raw', 'patch_pool': 'mean', 'rank_weight': 0.10,
}


def normalize_feature_map(feature_map):
    B, C, H, W = feature_map.shape
    feature_map_flat = feature_map.view(B, C, -1)
    sum_feature_map = feature_map_flat.sum(dim=2, keepdim=True)
    EPSILON = 1e-9
    sum_feature_map = torch.clamp(sum_feature_map, min=EPSILON)
    normalized_feature_map = feature_map_flat / sum_feature_map.expand_as(feature_map_flat)
    return normalized_feature_map


def bhattacharyya_distance(P, Q):
    BC_coefficient = torch.sqrt(P * Q).sum(dim=2)
    BC_coefficient = torch.clamp(BC_coefficient, min=1e-9)
    bhattacharyya_dist = -torch.log(BC_coefficient)
    mean_bhattacharyya_dist = bhattacharyya_dist.mean(dim=1)
    return mean_bhattacharyya_dist


def compute_tanimoto_for_feature_maps(tensor1, tensor2,  eps=1e-6):
    assert tensor1.shape == tensor2.shape
    assert tensor1.device == tensor2.device

    if len(tensor1.shape) == 4:
        tensor1_flat = tensor1.view(tensor1.size(0), tensor1.size(1), -1)
        tensor2_flat = tensor2.view(tensor2.size(0), tensor2.size(1), -1)
        intersection = torch.sum(tensor1_flat * tensor2_flat, dim=2)
        union = torch.sum(tensor1_flat ** 2, dim=2) + torch.sum(tensor2_flat ** 2, dim=2) - intersection
        union = union + eps
        tanimoto = intersection / union
        return tanimoto.mean(dim=1)
    elif len(tensor1.shape) == 3:
        intersection = torch.sum(tensor1 * tensor2, dim=2)
        union = torch.sum(tensor1 ** 2, dim=2) + torch.sum(tensor2 ** 2, dim=2) - intersection
        union = union + eps
        tanimoto = intersection / union
        return tanimoto.mean(dim=1)


class ResNet50(nn.Module):
    """ImageNet backbone; parameters and BatchNorm statistics remain frozen."""
    def __init__(self):
        super().__init__()
        self.chns = [64, 256, 512, 1024, 2048]
        # Retain original checkpoint buffers and construction order.
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))
        features = list(models.resnet50(pretrained=True)._modules.values())
        self.stage1 = nn.Sequential()
        self.stage2 = nn.Sequential()
        self.stage3 = nn.Sequential()
        self.stage4 = nn.Sequential()
        self.stage5 = nn.Sequential()
        for stage, indices in ((self.stage1, range(0, 4)),
                               (self.stage2, range(4, 5)),
                               (self.stage3, range(5, 6)),
                               (self.stage4, range(6, 7)),
                               (self.stage5, range(7, 8))):
            for index in indices:
                stage.add_module(str(index), features[index])
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        # Input normalization is performed once by PairedImageDataset.
        outputs = [x]
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4, self.stage5):
            x = stage(x)
            outputs.append(x)
        return outputs


class MultiHeadTopAttention(nn.Module):
    """Fixed h=4, k=5, r=16 with independent Top-k selection for each image."""
    def __init__(self, in_channels):
        super().__init__()
        self.k = 5
        self.num_heads = 4
        self.head_dim = max(1, in_channels // 4 // 16)
        self.proj_channels = self.head_dim * 4 * 8
        self.channel_adjust = (
            nn.Conv2d(in_channels, self.proj_channels, kernel_size=1)
            if self.proj_channels != in_channels else nn.Identity())
        # Kept for identical B0 initialization order and checkpoint tensor keys.
        # This compatibility layer is unused in B0's forward computation.
        self.channel_restore = (
            nn.Conv2d(self.proj_channels, in_channels, kernel_size=1)
            if self.proj_channels != in_channels else None)
        per_head = self.proj_channels // 4
        self.query_convs = nn.ModuleList([
            nn.Conv2d(per_head, self.head_dim, kernel_size=1) for _ in range(4)])
        self.key_convs = nn.ModuleList([
            nn.Conv2d(per_head, self.head_dim, kernel_size=1) for _ in range(4)])
        self.value_convs = nn.ModuleList([
            nn.Conv2d(per_head, per_head, kernel_size=1) for _ in range(4)])
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        x = self.channel_adjust(x)
        heads = torch.chunk(x, 4, dim=1)
        attentions, values = [], []
        for head, q_conv, k_conv, v_conv in zip(
                heads, self.query_convs, self.key_convs, self.value_convs):
            query = q_conv(head).flatten(2)
            key = k_conv(head).flatten(2)
            value = v_conv(head).flatten(2)
            scores = torch.bmm(query.transpose(1, 2), key) * self.scale
            probabilities = torch.softmax(scores, dim=-1)
            attentions.append(probabilities.sum(dim=1))
            values.append(value)
        position_attention = torch.stack(attentions, dim=-1).mean(dim=-1)
        if self.k > position_attention.size(1):
            raise ValueError('Top-k exceeds the feature-map spatial size.')
        _, indices = torch.topk(position_attention, self.k, dim=-1)
        selected = []
        for value in values:
            expanded = indices.unsqueeze(1).expand(x.size(0), value.size(1), self.k)
            selected.append(torch.gather(value, 2, expanded))
        return torch.cat(selected, dim=1).transpose(1, 2)


class BDTC_M(nn.Module):
    """Single B0 architecture; no model variants or structural switches."""
    def __init__(self):
        super().__init__()
        self.feature_extractor = ResNet50()
        self.weight_bd = nn.Parameter(torch.ones(4))
        self.weight_tcg = nn.Parameter(torch.ones(3))
        self.weight_tcl = nn.Parameter(torch.ones(3))
        self.weight_tc = nn.Parameter(torch.ones(2))
        self.wf = nn.Parameter(torch.ones(2))
        self.top_Atten3 = MultiHeadTopAttention(512)
        self.top_Atten4 = MultiHeadTopAttention(1024)
        self.top_Atten5 = MultiHeadTopAttention(2048)

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    @staticmethod
    def _stage_scores(logits, scores):
        weights = torch.exp(logits) / torch.exp(logits).sum()
        return sum(weight * score for weight, score in zip(weights, scores))

    def forward(self, x, y):
        if x.ndim != 5 or y.shape != x.shape:
            raise ValueError('Expected paired [batch, patches, channels, height, width] tensors.')
        batch, patches, channels, height, width = x.shape
        distorted = self.feature_extractor(x.reshape(batch * patches, channels, height, width))
        reference = self.feature_extractor(y.reshape(batch * patches, channels, height, width))
        bd_scores = [bhattacharyya_distance(normalize_feature_map(distorted[index]),
                                            normalize_feature_map(reference[index]))
                     for index in (1, 2, 3, 4)]
        bd_score = 1.0 - self._stage_scores(self.weight_bd, bd_scores)
        global_scores = [compute_tanimoto_for_feature_maps(distorted[index], reference[index])
                         for index in (3, 4, 5)]
        local_scores = [compute_tanimoto_for_feature_maps(attention(distorted[index]),
                                                        attention(reference[index]))
                        for index, attention in ((3, self.top_Atten3),
                                                  (4, self.top_Atten4),
                                                  (5, self.top_Atten5))]
        global_score = self._stage_scores(self.weight_tcg, global_scores)
        local_score = self._stage_scores(self.weight_tcl, local_scores)
        tc_score = self.weight_tc[0] * global_score + self.weight_tc[1] * local_score
        patch_scores = self.wf[0] * bd_score + self.wf[1] * tc_score
        return patch_scores.reshape(batch, patches).mean(dim=1)
