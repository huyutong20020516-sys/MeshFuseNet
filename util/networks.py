import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv

from .graph import neighbor_mean


def face_graph_features(batch):
    """Build the seven face features from centroids, input normals and relative areas."""
    triangles = batch.noisy[batch.faces]
    cross = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = cross.norm(dim=-1, keepdim=True)
    centers = batch.H_0[batch.faces, :3].mean(dim=1)
    return torch.cat((centers, batch.x_norm, areas / areas.mean().clamp_min(1e-12)), dim=1)


class MeshRefineNet(nn.Module):
    def __init__(self, in_channels, channels, dropout):
        super().__init__()
        half = channels // 2
        self.main_path = nn.Sequential(
            nn.Linear(in_channels, half), nn.BatchNorm1d(half), nn.ReLU(), nn.Dropout(dropout)
        )
        self.bypass_path = nn.Sequential(
            nn.ELU(), nn.Linear(in_channels, half), nn.BatchNorm1d(half)
        )
        self.aggregation = nn.Sequential(
            nn.Linear(2 * half, channels), nn.BatchNorm1d(channels),
            nn.ReLU(), nn.Dropout(dropout)
        )

    def forward(self, x):
        y_1 = self.main_path(x)
        y_2 = self.bypass_path(x)
        return self.aggregation(torch.cat((y_1, y_2), dim=-1))


class GraphPooling(nn.Module):
    def forward(self, x, level):
        clique_size = level.clique_size
        x_pool = x.new_zeros((clique_size.numel(), x.size(-1)))
        x_pool = x_pool.index_add(0, level.clique_index, x)
        return x_pool / clique_size[:, None]


class GraphUnpooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma_logit = nn.Parameter(torch.full((channels,), math.log(0.1 / 0.9)))
        self.refine = nn.Linear(channels, channels)

    def forward(self, x_pool, skip, level):
        x_unpool = x_pool[level.clique_index]
        gamma = self.gamma_logit.sigmoid()
        x_final = (1 - gamma) * x_unpool + gamma * skip
        return F.relu(self.refine(x_final))


class MMPD(nn.Module):
    def __init__(self, in_channels, channels, levels, dropout, *, fine_attention=False):
        super().__init__()
        self.mesh_refine_net = MeshRefineNet(in_channels, channels, dropout)
        self.fine_attention = GATConv(channels, channels) if fine_attention else None
        self.graph_pooling = GraphPooling()
        self.encoder = nn.ModuleList(GCNConv(channels, channels) for _ in range(levels - 1))
        self.graph_unpooling = nn.ModuleList(GraphUnpooling(channels) for _ in range(levels - 1))
        self.decoder = nn.ModuleList(
            MeshRefineNet(2 * channels, channels, dropout) for _ in range(levels - 1)
        )
        self.displacement = nn.Linear(channels, 3)

    def forward(self, batch, *, position_features=None):
        if position_features is None:
            position_features = getattr(batch, "H_pos", None)
        if position_features is None:
            position_features = batch.H_0
        x = self.mesh_refine_net(position_features)
        if self.fine_attention is not None:
            x = F.leaky_relu(self.fine_attention(x, batch.G_V))
        skips = []
        for gcn, level in zip(self.encoder, batch.hierarchy, strict=True):
            skips.append(x)
            x_pool = self.graph_pooling(x, level)
            x = F.relu(gcn(x_pool, level.edge_index, level.edge_weight))
        for unpool, refine, skip, level in zip(
            self.graph_unpooling, self.decoder, reversed(skips),
            reversed(batch.hierarchy), strict=True
        ):
            x = refine(torch.cat((unpool(x, skip, level), skip), dim=-1))
        return batch.x_pos + self.displacement(x).float()


class AttentionNormalNet(nn.Module):
    def __init__(self, in_channels, channels, dropout):
        super().__init__()
        self.gcn = GCNConv(in_channels, channels)
        self.gat1 = GATConv(channels, channels)
        self.gat2 = GATConv(channels, channels)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(channels)
        self.fusion = nn.Linear(channels + in_channels, channels)

    def forward(self, H_0, G_V):
        H_1 = F.relu(self.gcn(H_0, G_V))
        H_2 = self.gat1(H_1, G_V)
        H_3 = self.layer_norm(self.dropout(F.elu(H_2)))
        H_4 = self.gat2(H_3, G_V)
        H_fuse = self.fusion(torch.cat((H_4, H_0), dim=-1))
        return self.dropout(F.elu(H_fuse))


class ChannelGate(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.projection = nn.Conv1d(channels, channels, 1, groups=groups)
        nn.init.zeros_(self.projection.weight)
        nn.init.ones_(self.projection.bias)

    def forward(self, features, local_mean):
        gate = self.projection(local_mean[:, :, None]).squeeze(-1).sigmoid()
        return gate * features


class PatchGate(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, channels)
        self.projection = nn.Conv1d(channels, channels, 1, groups=groups)
        nn.init.zeros_(self.projection.weight)
        nn.init.ones_(self.projection.bias)

    def forward(self, features, local_mean):
        deviation = self.group_norm(features - local_mean)
        gate = self.projection(deviation[:, :, None]).squeeze(-1).sigmoid()
        return gate * features


class InterGroupMix(nn.Linear):
    pass


class CuspAwareVertexAttention(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.groups = groups
        self.channel_gate = ChannelGate(channels // 2, groups)
        self.patch_gate = PatchGate(channels // 2, groups)
        self.inter_group_mix = InterGroupMix(channels, channels)

    def forward(self, H_v, G_V):
        N, C = H_v.shape
        grouped = H_v.reshape(N, self.groups, C // self.groups)
        mean = neighbor_mean(H_v, G_V).reshape_as(grouped)
        H_k1, H_k2 = grouped.chunk(2, dim=-1)
        mean_k1, mean_k2 = mean.chunk(2, dim=-1)
        channel = self.channel_gate(H_k1.reshape(N, -1), mean_k1.reshape(N, -1))
        patch = self.patch_gate(H_k2.reshape(N, -1), mean_k2.reshape(N, -1))
        gated = torch.cat(
            (channel.reshape_as(H_k1), patch.reshape_as(H_k2)), dim=-1
        ).reshape(N, C)
        return self.inter_group_mix(gated)


class LGE_N(nn.Module):
    def __init__(self, in_channels, channels, groups, dropout):
        super().__init__()
        self.attention_normal_net = AttentionNormalNet(in_channels, channels, dropout)
        self.cusp_aware_vertex_attention = CuspAwareVertexAttention(channels, groups)
        self.normal_projection = nn.Linear(channels, 3)

    def forward(self, batch, *, face_features=None):
        if face_features is None:
            face_features = getattr(batch, "H_face", None)
        features, graph = (batch.H_0, batch.G_V) if face_features is None else (face_features, batch.G_F)
        features = self.attention_normal_net(features, graph)
        features = self.cusp_aware_vertex_attention(features, graph)
        return F.normalize(self.normal_projection(features).float(), dim=-1)


class MeshFuseNet(nn.Module):
    """Predict vertex positions and unit normals on a mesh graph.

    Set `fine_attention=True` to apply full-resolution graph attention before
    pooling. Use `position_channels` with custom vertex position features.
    Pass `face_features=face_graph_features(batch)` to predict one normal per
    face using the face graph. By default the model predicts one per vertex.
    """

    def __init__(self, in_channels=7, channels=128, groups=4, levels=3, dropout=0.1,
                 *, position_channels=None, fine_attention=False):
        super().__init__()
        if channels < 4 * groups or channels % (2 * groups):
            raise ValueError("Channels must divide into two parts per group with at least two channels each")
        self.mmpd = MMPD(in_channels if position_channels is None else position_channels, channels, levels, dropout,
                         fine_attention=fine_attention)
        self.lge_n = LGE_N(in_channels, channels, groups, dropout)

    def forward(self, batch, *, position_features=None, face_features=None):
        positions = self.mmpd(batch, position_features=position_features)
        normals = self.lge_n(batch, face_features=face_features)
        return positions, normals
