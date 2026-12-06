# Copyright 2022-2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
import pathlib

import torch
import polars as pl

from CustomEmbeddings import CustomEmbeddings, PoincareEmbeddings
from Predictor import build_model_spec, load_model


class InitStrategy(ABC):
    @abstractmethod
    def initialize(self, model, parameters):
        pass


class DefaultInitStrategy(InitStrategy):
    def initialize(self, model, parameters):
        model_instance = model(**parameters["model_parameters"])
        model_class = parameters["model_parameters"].get(
            "model_type", getattr(model_instance, "name", type(model_instance).__name__)
        )
        self.resolved_spec = build_model_spec(
            model_class=model_class,
            model_parameters=parameters["model_parameters"],
            model_instance=model_instance,
            temporal_settings=parameters["estimator_settings"].get("temporal_settings"),
        )
        return model_instance


class FinetuneInitStrategy(InitStrategy):
    def initialize(self, model, parameters):
        path = parameters["estimator_settings"]["finetune_model_path"]
        model_instance, source_spec = load_model(path)
        for param in model_instance.parameters():
            param.requires_grad = False
        model_instance.reset_head()
        temporal_settings = source_spec.get("temporal_settings")
        if temporal_settings is None:
            temporal_settings = parameters["estimator_settings"].get("temporal_settings")
        self.resolved_spec = {
            "model_class": source_spec["model_class"],
            "model_kwargs": source_spec["model_kwargs"],
            "feature_info": source_spec["feature_info"],
            "custom_embedding": source_spec["custom_embedding"],
            "temporal_settings": temporal_settings,
        }
        return model_instance


class CustomEmbeddingInitStrategy(InitStrategy):
    def __init__(self, embedding_class: str, embedding_file: str, freeze: bool = True,
                 curvature: float = 1.0):
        self.embedding_class = embedding_class
        self.embedding_file = embedding_file
        self.freeze = freeze
        self.curvature = float(curvature)
        self.class_names_to_class = {
            "CustomEmbeddings": CustomEmbeddings,
            "PoincareEmbeddings": PoincareEmbeddings,
        }

    def initialize(self, model, parameters):
        file_path = pathlib.Path(self.embedding_file)
        # A concept vector stands for the concept, not for a value, so only
        # binary covariates get one. Numeric covariates, such as measurement
        # values, keep their regular embedding, which is scaled by the value.
        data_reference = (
            parameters["model_parameters"]["feature_info"].data_reference
            .filter(pl.col("isBinary") != "N")
            .with_columns(pl.col("conceptId").cast(pl.Int64))
        )

        model = DefaultInitStrategy().initialize(model, parameters) 
        # files saved from GPU tensors load on machines without that GPU
        embeddings = torch.load(file_path, map_location="cpu", weights_only=True)

        if "concept_ids" not in embeddings.keys():
            raise KeyError(
                "The embeddings file does not contain the required 'concept_ids' key"
            )
        if "embeddings" not in embeddings.keys():
            raise KeyError(
                "The embeddings file does not contain the required 'embeddings' key"
            )
        if embeddings["concept_ids"].dtype != torch.long:
            raise TypeError(
                "The 'concept_ids' key in the embeddings file must be of type torch.long"
            )
        if embeddings["embeddings"].dtype != torch.float:
            raise TypeError(
                "The 'embeddings' key in the embeddings file must be of type torch.float"
            )

        # Ensure that the model has an embedding layer
        if not hasattr(model, "embedding"):
            raise AttributeError(
                f"The model: {model.name} does not have an embedding layer named 'embedding' as "
                f"required for custom embeddings"
            )

        # Match each covariate column to its row in the embeddings file. Columns
        # are one-based because zero is the padding index. Concepts in the file
        # that are not in the training data are out of vocabulary and dropped.
        embedding_rows = pl.DataFrame(
            {
                "conceptId": embeddings["concept_ids"].tolist(),
                "embeddingRow": list(range(embeddings["concept_ids"].shape[0])),
            },
            schema_overrides={"conceptId": pl.Int64},
        )
        matches = (
            data_reference.select("conceptId", "columnId")
            .join(embedding_rows, on="conceptId", how="inner")
            .sort("embeddingRow", "columnId")
        )
        # with several vectors for one concept there is no right one to choose
        repeated = (
            matches.group_by("conceptId")
            .agg(pl.col("embeddingRow").n_unique().alias("vectors"))
            .filter(pl.col("vectors") > 1)
            .sort("conceptId")
        )
        if repeated.height > 0:
            shown = ", ".join(str(concept) for concept in repeated["conceptId"].head(10).to_list())
            more = " and more" if repeated.height > 10 else ""
            raise ValueError(
                "The embeddings file has more than one vector for concept IDs "
                f"{shown}{more}. Keep one vector per concept."
            )
        custom_indices = torch.as_tensor(matches["columnId"].to_list(), dtype=torch.long)
        custom_weights = embeddings["embeddings"][matches["embeddingRow"].to_list()]
        embedding_class = self.class_names_to_class[self.embedding_class]
        extra = dict()
        if embedding_class is PoincareEmbeddings:
            # strategies saved with models from before curvature was a setting
            extra["curvature"] = getattr(self, "curvature", 1.0)
        model.embedding = embedding_class(
            custom_embedding_weights=custom_weights,
            embedding_dim=model.embedding.embedding_dim,
            feature_info=parameters["model_parameters"]["feature_info"],
            custom_indices=custom_indices,
            freeze=self.freeze,
            **extra,
        )
        model_class = parameters["model_parameters"].get(
            "model_type", getattr(model, "name", type(model).__name__)
        )
        self.resolved_spec = build_model_spec(
            model_class=model_class,
            model_parameters=parameters["model_parameters"],
            model_instance=model,
            temporal_settings=parameters["estimator_settings"].get("temporal_settings"),
        )
        return model


INIT_STRATEGIES = {
    "finetune": FinetuneInitStrategy,
    "customEmbedding": CustomEmbeddingInitStrategy,
}


def create_init_strategy(spec):
    """Build the init strategy that the settings describe.

    The settings give it as plain data: a dict with the strategy's ``name`` and
    its options. Models saved before that hold the strategy object itself.
    """
    if spec is None:
        return DefaultInitStrategy()
    if isinstance(spec, InitStrategy):
        return spec
    options = dict(spec)
    name = options.pop("name")
    if name not in INIT_STRATEGIES:
        raise ValueError(
            f"Unknown init strategy {name!r}; known are {', '.join(INIT_STRATEGIES)}"
        )
    return INIT_STRATEGIES[name](**options)
