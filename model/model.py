from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from .flexpert import FlexPert


@dataclass
class OmicsBatch:
    values: tuple
    observed: tuple

    def validate(self, dimensions):
        if len(self.values) != len(dimensions) or len(self.observed) != len(dimensions):
            raise ValueError('BON requires the configured observed omics modalities')
        batch = len(self.values[0])
        if not batch:
            raise ValueError('Empty omics batch')
        for x, mask, width in zip(self.values, self.observed, dimensions):
            if x.shape != (batch, width) or mask.shape != x.shape or mask.dtype != torch.bool:
                raise ValueError('Omics value/observation dimensions differ')
            if not torch.isfinite(x).all() or not mask.any(dim=1).all():
                raise ValueError('Selected omics requires finite input and observations in every modality')
        return self


class GaussianEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, dropout):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                      nn.ReLU(), nn.Dropout(dropout))
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.features(x)
        return self.mean(h), self.logvar(h).clamp(-10., 10.)


def gaussian_kl(mu, lv, target_mu=None, target_lv=None):
    if target_mu is None:
        return .5 * (mu.square() + lv.exp() - 1 - lv).mean(dim=-1)
    return .5 * (target_lv - lv + (lv.exp() + (mu - target_mu).square()) * (-target_lv).exp() - 1).mean(dim=-1)


def contrastive_loss(embedding, labels, groups=None, margin=1.):
    """Cancer-type margin contrastive loss over valid, distinct biological cells."""
    distances = torch.cdist(embedding, embedding)
    valid = labels.ge(0)
    pairs = valid[:, None] & valid[None, :]
    pairs.fill_diagonal_(False)
    if groups is not None:
        pairs &= groups[:, None].ne(groups[None, :])
    positive = pairs & labels[:, None].eq(labels[None, :])
    negative = pairs & labels[:, None].ne(labels[None, :])
    zero = embedding.sum() * 0.
    same = distances[positive].mean() if positive.any() else zero
    different = F.relu(margin - distances[negative]).mean() if negative.any() else zero
    return same + different


class COVE(nn.Module):
    def __init__(self, dimensions=(19811, 19811, 19811), latent_dim=64, encoder_hidden=128,
                 hidden_dim=128, dropout=.1, kl_weight=.001):
        super().__init__()
        if len(dimensions) != 3 or min(dimensions) < 1:
            raise ValueError('COVE requires three positive modality dimensions')
        self.dimensions = tuple(dimensions)
        self.modalities = len(dimensions)
        self.kl_weight = kl_weight
        self.encoders = nn.ModuleList(nn.ModuleList(
            GaussianEncoder(width, encoder_hidden, latent_dim, dropout) for _ in range(self.modalities))
            for width in self.dimensions)
        self.decoders = nn.ModuleList(nn.Sequential(nn.Linear(latent_dim, encoder_hidden), nn.ReLU(),
                                                   nn.Linear(encoder_hidden, width)) for width in dimensions)
        self.fuse = nn.Sequential(nn.Linear(self.modalities * latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.discriminator = nn.Sequential(nn.Linear(latent_dim, 16), nn.ReLU(), nn.Linear(16, self.modalities))
        self.infer_discriminators = nn.ModuleList(nn.Sequential(nn.Linear(latent_dim, 16), nn.ReLU(),
                                                               nn.Linear(16, 2)) for _ in range(self.modalities))

    def discriminator_parameters(self):
        return list(self.discriminator.parameters()) + list(self.infer_discriminators.parameters())

    def statistics(self, features):
        features.validate(self.dimensions)
        stats = [[self.encoders[src][target](features.values[src]) for target in range(self.modalities)] for src in range(self.modalities)]
        cross = []
        joints = []
        for target in range(self.modalities):
            mus = torch.stack([stats[s][target][0] for s in range(self.modalities) if s != target], dim=1)
            logvars = torch.stack([stats[s][target][1] for s in range(self.modalities) if s != target], dim=1)
            precision = (-logvars).exp()
            total = precision.sum(dim=1)
            mu = (precision * mus).sum(dim=1) / total
            lv = -total.log()
            cross.append((mu, lv))
            joints.append((stats[target][target][0] + mu) / 2.)
        return stats, cross, torch.cat(joints, dim=1)

    def forward(self, features):
        return self.fuse(self.statistics(features)[2])

    def adversarial_losses(self, stats, cross, detach=False):
        modal, infer = [], []
        for i in range(self.modalities):
            real, inferred = stats[i][i][0], cross[i][0]
            if detach:
                real, inferred = real.detach(), inferred.detach()
            modal.append(F.cross_entropy(self.discriminator(real), torch.full((len(real),), i, device=real.device, dtype=torch.long)))
            discriminator = self.infer_discriminators[i]
            infer.append(F.cross_entropy(discriminator(real), torch.ones(len(real), device=real.device, dtype=torch.long))
                         + F.cross_entropy(discriminator(inferred), torch.zeros(len(real), device=real.device, dtype=torch.long)))
        return torch.stack(modal).mean(), torch.stack(infer).mean()

    def pretraining_losses(self, features, labels, groups=None, stochastic=True):
        stats, cross, embedding = self.statistics(features)
        self_elbo, cross_elbo, infer_consistency = embedding.new_zeros(()), embedding.new_zeros(()), embedding.new_zeros(())
        def sample(mu, lv):
            return mu + torch.randn_like(mu) * (.5 * lv).exp() if stochastic else mu
        def reconstruct(target, z):
            mask = features.observed[target]
            residual = (self.decoders[target](z) - features.values[target]).square()
            return ((residual * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()
        for i in range(self.modalities):
            mu, lv = stats[i][i]
            cross_mu, cross_lv = cross[i]
            self_elbo = self_elbo + reconstruct(i, sample(mu, lv)) + self.kl_weight * gaussian_kl(mu, lv).mean()
            cross_elbo = (cross_elbo + reconstruct(i, sample(cross_mu, cross_lv))
                          + self.kl_weight * gaussian_kl(cross_mu, cross_lv).mean()
                          + (cross_mu - mu).square().mean()
                          + self.kl_weight * gaussian_kl(cross_mu, cross_lv, mu, lv).mean())
            for src in range(self.modalities):
                if src != i:
                    infer_consistency = infer_consistency + (stats[src][i][0] - mu).square().mean()
        self_elbo, cross_elbo = self_elbo / self.modalities, cross_elbo / self.modalities
        infer_consistency = infer_consistency / self.modalities
        modal, infer = self.adversarial_losses(stats, cross)
        contrastive = contrastive_loss(embedding, labels, groups)
        return {'self_elbo': self_elbo, 'cross_elbo': cross_elbo,
                'infer_consistency': infer_consistency, 'modal_discriminator': modal,
                'infer_discriminator': infer, 'contrastive': contrastive}


def cove_objective(parts, config, include_adversarial=True):
    generative = parts['self_elbo'] + config['cross_weight'] * (
        parts['cross_elbo'] + parts['infer_consistency'].square())
    generative = generative + config['contrastive_weight'] * parts['contrastive']
    if include_adversarial:
        generative = generative - config['adversarial_weight'] * (parts['modal_discriminator'] + parts['infer_discriminator'])
    return generative



class BreastOmicsDR(nn.Module):
    def __init__(self, dimensions=(19811, 19811, 19811), hidden_dim=128,
                 latent_dim=64, encoder_hidden=128, dropout=.1,
                 window_size=32, slide_step=16, attention_dim=64, kl_weight=.01):
        super().__init__()
        self.cove = COVE(dimensions, latent_dim, encoder_hidden, hidden_dim, dropout, kl_weight)
        self.drug = nn.Sequential(nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.flexpert = FlexPert(hidden_dim, window_size, slide_step, attention_dim, dropout)

    def forward(self, drug_features, cell_features):
        return self.flexpert(self.cove(cell_features), self.drug(drug_features)).reshape(-1)
