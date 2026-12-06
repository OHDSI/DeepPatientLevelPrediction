# Copyright 2022-2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import math

import torch
import torch.nn as nn

from Dataset import FeatureInfo
from Embeddings import Embedding


class CustomEmbeddings(nn.Module):
    def __init__(
        self,
        custom_embedding_weights: torch.Tensor,
        embedding_dim: int,
        feature_info: FeatureInfo,
        custom_indices: torch.Tensor,
        freeze: bool = True,
    ):
        """
        Custom embeddings class that allows for the use of custom embeddings
        in addition to regular embeddings. The custom embeddings are
        initialized with the provided weights and can be either trainable
        or frozen. The regular embeddings are initialized with random
        weights.

        Args:
            custom_embedding_weights: shape N x D where N is the number of
                custom embeddings and D is the embedding dimension
            embedding_dim: the dimension of the regular embeddings
            num_regular_embeddings: the number of regular embeddings
            custom_indices: indices of the custom embeddings in the regular
                vocabulary
            freeze: whether to freeze the custom embeddings or not

        Returns:
            A CustomEmbeddings object
        """
        super(CustomEmbeddings, self).__init__()
        num_custom_embeddings = custom_embedding_weights.shape[0]
        # make sure padding idx refers to all zero embeddings at position 0
        custom_embedding_weights = torch.cat(
            [
                custom_embedding_weights.new_zeros(1, custom_embedding_weights.shape[1]),
                custom_embedding_weights,
            ]
        )
        self.custom_embeddings = nn.Embedding.from_pretrained(
            custom_embedding_weights, freeze=freeze, padding_idx=0
        )
        self.custom_embeddings_trainable = nn.Embedding(
            num_custom_embeddings + 1, custom_embedding_weights.shape[-1], padding_idx=0
        )
        assert (
            self.custom_embeddings_trainable.weight.shape
            == custom_embedding_weights.shape
        )
        nn.init.zeros_(
            self.custom_embeddings_trainable.weight
        )  # initialize trainable embeddings to 0
        num_regular_embeddings = feature_info.get_vocabulary_size()

        self.regular_embeddings = Embedding(embedding_dim, feature_info=feature_info)

        self.register_buffer("custom_indices", custom_indices)

        if custom_embedding_weights.shape[1] != embedding_dim:
            self.linear_transform = nn.Linear(
                custom_embedding_weights.shape[1], embedding_dim
            )
        else:
            self.linear_transform = nn.Identity()

        # create a tensor that such that tensor[input] will give the index of 
        # the custom embedding in self.custom_embeddings
        # the first index is 0, which is the padding index
        vocab_to_custom = torch.zeros(num_regular_embeddings + 1, dtype=torch.long)
        vocab_to_custom[custom_indices] = torch.arange(1, custom_indices.shape[0] + 1)
        self.register_buffer("vocab_to_custom", vocab_to_custom)

        vocab_to_regular = torch.zeros(num_regular_embeddings + 1, dtype=torch.long)
        regular_indices = torch.where(vocab_to_custom == 0)[0]
        vocab_to_regular[regular_indices] = torch.arange(
            0, num_regular_embeddings - custom_indices.shape[0] + 1
        )
        self.register_buffer("vocab_to_regular", vocab_to_regular)

    @classmethod
    def from_config(
        cls,
        num_custom: int,
        custom_dim: int,
        embedding_dim: int,
        feature_info: FeatureInfo,
        freeze: bool = True,
    ) -> "CustomEmbeddings":
        """Allocate a CustomEmbeddings skeleton whose weights and routing buffers
        will be populated by ``load_state_dict()``."""
        num_custom = int(num_custom)
        custom_dim = int(custom_dim)
        embedding_dim = int(embedding_dim)
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.custom_embeddings = nn.Embedding(
            num_custom + 1, custom_dim, padding_idx=0
        )
        obj.custom_embeddings.weight.requires_grad = not bool(freeze)
        obj.custom_embeddings_trainable = nn.Embedding(
            num_custom + 1, custom_dim, padding_idx=0
        )
        num_regular_embeddings = feature_info.get_vocabulary_size()
        obj.regular_embeddings = Embedding(embedding_dim, feature_info=feature_info)
        obj.register_buffer(
            "custom_indices", torch.zeros(num_custom, dtype=torch.long)
        )
        if custom_dim != embedding_dim:
            obj.linear_transform = nn.Linear(custom_dim, embedding_dim)
        else:
            obj.linear_transform = nn.Identity()
        obj.register_buffer(
            "vocab_to_custom",
            torch.zeros(num_regular_embeddings + 1, dtype=torch.long),
        )
        obj.register_buffer(
            "vocab_to_regular",
            torch.zeros(num_regular_embeddings + 1, dtype=torch.long),
        )
        return obj

    def get_config(self) -> dict:
        return {
            "class": type(self).__name__,
            "num_custom": int(self.custom_embeddings.num_embeddings - 1),
            "custom_dim": int(self.custom_embeddings.embedding_dim),
            "embedding_dim": int(self.regular_embeddings.embedding_dim),
            "freeze": not bool(self.custom_embeddings.weight.requires_grad),
        }

    @staticmethod
    def process_custom_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
        return embeddings  # default is identity for Euclidian embeddings

    def forward(self, x):
        # split a copy, so that the caller's batch keeps its custom features,
        # which RealMLP uses again after the embedding
        x = dict(x)
        feature_ids = x["feature_ids"]
        custom_embeddings_mask = torch.isin(feature_ids,
                                            self.custom_indices.to(feature_ids.device))
        custom_features = torch.where(custom_embeddings_mask, feature_ids, 0)
        x["feature_ids"] = torch.where(custom_embeddings_mask, 0, feature_ids)
        x["feature_values"] = torch.where(custom_embeddings_mask, 0.0, x["feature_values"])
        custom_mapped_features = self.vocab_to_custom[custom_features]
        custom_embeddings = self.custom_embeddings(custom_mapped_features)
        custom_embeddings = self.process_custom_embeddings(custom_embeddings)
        custom_embeddings = custom_embeddings + self.custom_embeddings_trainable(
            custom_mapped_features
        )
        # the projection applies to custom features only, so that its bias is
        # not added for padding or regular features
        mask = custom_embeddings_mask.unsqueeze(-1).to(dtype=custom_embeddings.dtype)
        regular_embeddings = self.regular_embeddings(x)
        return self.linear_transform(custom_embeddings) * mask + regular_embeddings


def check_poincare_points(points: torch.Tensor, curvature: float) -> None:
    """Check that the points lie inside the Poincare ball with curvature -c.

    Points of that ball have a norm below 1 / sqrt(c).
    """
    if not math.isfinite(curvature) or curvature <= 0:
        raise ValueError(f"The curvature must be a positive number, not {curvature}")
    if not torch.isfinite(points).all():
        raise ValueError("The Poincare embeddings contain values that are not finite")
    # on the CPU, because some devices, such as MPS, have no float64
    norms = points.detach().to(device="cpu", dtype=torch.float64).norm(dim=-1)
    radii = math.sqrt(curvature) * norms
    outside = radii >= 1.0
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} of {norms.numel()} Poincare embeddings are not "
            f"inside the Poincare ball with curvature -{curvature:g}, where the norm "
            f"must be below 1 / sqrt({curvature:g}) = {1.0 / math.sqrt(curvature):.4g}. "
            f"The largest norm is {norms.max().item():.4g}. Check the curvature the "
            "embeddings were trained with. A model saved by an earlier version with "
            "these embeddings mapped them wrongly and needs retraining."
        )
    # the log map computes in the precision of the points, where a radius above
    # the largest value below 1 rounds to 1
    largest_radius = 1.0 - torch.finfo(points.dtype).eps / 2
    too_close = radii > largest_radius
    if too_close.any():
        raise ValueError(
            f"{int(too_close.sum())} of {norms.numel()} Poincare embeddings are too "
            f"close to the boundary of the ball to be mapped in {points.dtype}: "
            f"sqrt({curvature:g}) times their norm is above {largest_radius!r}. "
            "Project them further inside the ball, or use a higher precision."
        )


def logmap0(points: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Map points of the Poincare ball with curvature -c to the tangent space
    at the origin.

    Near the origin the scale factor comes from its series, which keeps the
    result and its gradient finite at zero, the padding embedding.
    """
    # scale before squaring, so that a small curvature cannot overflow
    z = (math.sqrt(curvature) * points).square().sum(dim=-1, keepdim=True)
    # the series 1 + z/3 + z^2/5 is off by about z^3/7, far below float precision
    small = z < 1e-4
    # torch.where also differentiates the branch it does not select, so that
    # branch gets inputs with a finite gradient
    z_exact = torch.where(small, torch.full_like(z, 0.25), z)
    # the largest radius below 1, so that rounding cannot reach the boundary
    # and points inside the ball are not clipped
    below_one = 1.0 - torch.finfo(points.dtype).eps / 2
    radius = z_exact.sqrt().clamp_max(below_one)
    z_series = torch.where(small, z, torch.zeros_like(z))
    scale = torch.where(
        small, 1 + z_series / 3 + z_series.square() / 5, torch.atanh(radius) / radius
    )
    return points * scale


class PoincareEmbeddings(CustomEmbeddings):
    """Custom embeddings that are points in the Poincare ball.

    The points are mapped to the tangent space at the origin, which is a
    Euclidean space. The trainable offsets are vectors in that tangent space
    too, so they are added to the mapped points, as for other custom
    embeddings.

    Args:
        curvature: the c of the ball with curvature -c that the embeddings
            were trained in. Libraries that constrain a curvature parameter,
            such as HypLL with softplus, have an effective c that differs from
            the parameter.
    """

    def __init__(self, custom_embedding_weights: torch.Tensor, *args,
                 curvature: float = 1.0, **kwargs):
        check_poincare_points(custom_embedding_weights, float(curvature))
        super().__init__(custom_embedding_weights, *args, **kwargs)
        if self.custom_embeddings.weight.requires_grad:
            # an optimizer step on the coordinates themselves can move them out
            # of the ball, which needs a Riemannian optimizer to prevent
            raise ValueError(
                "PoincareEmbeddings needs frozen embeddings. Training the points "
                "of the ball with a Euclidean optimizer can move them outside it. "
                "The trainable offsets adapt the embeddings in the tangent space."
            )
        self.curvature = float(curvature)

    @classmethod
    def from_config(
        cls,
        num_custom: int,
        custom_dim: int,
        embedding_dim: int,
        feature_info: FeatureInfo,
        freeze: bool = True,
        curvature: float = 1.0,
    ) -> "PoincareEmbeddings":
        curvature = float(curvature)
        if not math.isfinite(curvature) or curvature <= 0:
            raise ValueError(f"The curvature must be a positive number, not {curvature}")
        if not freeze:
            raise ValueError(
                "PoincareEmbeddings needs frozen embeddings. Training the points "
                "of the ball with a Euclidean optimizer can move them outside it. "
                "The trainable offsets adapt the embeddings in the tangent space."
            )
        obj = super().from_config(
            num_custom=num_custom,
            custom_dim=custom_dim,
            embedding_dim=embedding_dim,
            feature_info=feature_info,
            freeze=freeze,
        )
        obj.curvature = curvature
        return obj

    def get_config(self) -> dict:
        config = super().get_config()
        config["curvature"] = float(self.curvature)
        return config

    def validate_loaded_weights(self) -> None:
        check_poincare_points(self.custom_embeddings.weight[1:], self.curvature)

    def process_custom_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Apply the logmap0 function to the embeddings to project them to the
        tangent space at the origin.

        Args:
            embeddings: shape N x D where N is the number of embeddings and
                D is the embedding dimension

        Returns:
            A logmapped tensor of same shape as the input tensor
        """
        return logmap0(embeddings, self.curvature)
