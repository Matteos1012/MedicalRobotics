"""PointNetLK (Aoki et al., CVPR 2019): correspondence-free rigid registration."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    B = v.shape[0]
    zero = torch.zeros(B, dtype=v.dtype, device=v.device)
    return torch.stack(
        [
            torch.stack([zero, -v[:, 2], v[:, 1]], dim=1),
            torch.stack([v[:, 2], zero, -v[:, 0]], dim=1),
            torch.stack([-v[:, 1], v[:, 0], zero], dim=1),
        ],
        dim=1,
    )


def exp_map_se3(twist: torch.Tensor) -> torch.Tensor:
    """Convert (B, 6) twist [w, v] into (B, 4, 4) SE(3) matrix."""
    B = twist.shape[0]
    w, v = twist[:, :3], twist[:, 3:]
    theta = torch.norm(w, p=2, dim=1, keepdim=True)
    K = skew_symmetric(w)
    K2 = torch.bmm(K, K)
    I = torch.eye(3, dtype=twist.dtype, device=twist.device).unsqueeze(0).expand(B, 3, 3)

    safe_t = torch.where(theta < 1e-4, torch.ones_like(theta), theta)
    A = torch.where(theta < 1e-4, 1.0 - theta**2 / 6.0, torch.sin(safe_t) / safe_t).unsqueeze(2)
    B_coef = torch.where(theta < 1e-4, 0.5 - theta**2 / 24.0, (1.0 - torch.cos(safe_t)) / safe_t**2).unsqueeze(2)
    C_coef = torch.where(theta < 1e-4, 1.0 / 6.0 - theta**2 / 120.0, (safe_t - torch.sin(safe_t)) / safe_t**3).unsqueeze(2)

    R = I + A * K + B_coef * K2
    V = I + B_coef * K + C_coef * K2
    t = torch.bmm(V, v.unsqueeze(2)).squeeze(2)

    T = torch.zeros(B, 4, 4, dtype=twist.dtype, device=twist.device)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    T[:, 3, 3] = 1.0
    return T


class PointNetEncoder(nn.Module):
    """PointNet global descriptor without BatchNorm for smooth LK Jacobian."""

    def __init__(self, feature_dim: int = 1024, pooling: str = "avg"):
        super().__init__()
        self.pooling = pooling
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)
        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, feature_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.conv5(x)
        if self.pooling == "avg":
            return torch.mean(x, dim=2)
        return torch.max(x, dim=2)[0]


class PointNetLK(nn.Module):
    """Inverse Compositional Lucas-Kanade registration with PointNet features."""

    def __init__(self, feature_dim: int = 1024, pooling: str = "avg", max_iterations: int = 20, eps=(1e-3, 1e-3), scale: float = 150.0):
        super().__init__()
        self.encoder = PointNetEncoder(feature_dim=feature_dim, pooling=pooling)
        self.max_iterations = max_iterations
        self.eps = eps
        self.scale = scale

    @staticmethod
    def apply_transform(points: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        B, _, N = points.size()
        ones = torch.ones(B, 1, N, dtype=points.dtype, device=points.device)
        pts_h = torch.cat([points, ones], dim=1)
        return torch.bmm(T, pts_h)[:, :3, :]

    def _compute_jacobian(self, template_norm: torch.Tensor) -> torch.Tensor:
        B, C, N = template_norm.size()
        device, dtype = template_norm.device, template_norm.dtype
        f0 = self.encoder(template_norm)
        D = f0.shape[1]

        eps_vec = torch.tensor(
            [self.eps[0]] * 3 + [self.eps[1]] * 3, dtype=dtype, device=device
        )
        twist_pert = torch.diag(eps_vec).unsqueeze(0).expand(B, 6, 6).reshape(B * 6, 6)
        T_pert = exp_map_se3(twist_pert)
        t_exp = template_norm.unsqueeze(1).expand(B, 6, C, N).reshape(B * 6, C, N)
        t_pert = self.apply_transform(t_exp, T_pert)
        f_pert = self.encoder(t_pert).view(B, 6, D)
        J = (f_pert - f0.unsqueeze(1)).transpose(1, 2) / eps_vec.view(1, 1, 6)
        return J

    def forward(self, template: torch.Tensor, source: torch.Tensor):
        """
        Register source (B, 3, N_s) to template (B, 3, N_t) in millimetres.
        Centers both clouds by template centroid internally for well-conditioned rotations.
        """
        B = template.size(0)
        device, dtype = template.device, template.dtype

        centroid = template.mean(dim=2, keepdim=True)  # (B, 3, 1)
        t_norm = (template - centroid) / self.scale
        s_norm = (source - centroid) / self.scale

        T_norm = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(B, 4, 4).clone()
        f_template = self.encoder(t_norm)
        J = self._compute_jacobian(t_norm)
        JT = J.transpose(1, 2)
        H_damped = torch.bmm(JT, J) + 1e-4 * torch.eye(6, dtype=dtype, device=device).unsqueeze(0)

        curr_s = s_norm.clone()
        for _ in range(self.max_iterations):
            f_source = self.encoder(curr_s)
            r = f_template - f_source
            delta_xi = torch.linalg.solve(H_damped, torch.bmm(JT, r.unsqueeze(2))).squeeze(2)
            delta_T = exp_map_se3(delta_xi)
            T_norm = torch.bmm(delta_T, T_norm)
            curr_s = self.apply_transform(s_norm, T_norm)
            if torch.max(torch.abs(delta_xi)) < 1e-5:
                break

        # Map T_norm back to original mm frame:
        # p_t = R p_s + (c - R c + s * t_norm)
        R = T_norm[:, :3, :3]
        c = centroid.squeeze(2)  # (B, 3)
        t_mm = c - torch.bmm(R, c.unsqueeze(2)).squeeze(2) + T_norm[:, :3, 3] * self.scale

        T_final = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(B, 4, 4).clone()
        T_final[:, :3, :3] = R
        T_final[:, :3, 3] = t_mm
        aligned = self.apply_transform(source, T_final)
        return T_final, aligned
