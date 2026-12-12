# Copyright 2022-2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import hashlib
import pathlib
import shutil
import tempfile
import time
from typing import Optional, Union, Sequence

import duckdb
import polars as pl
import torch
from polars import LazyFrame
from torch.utils.data import Dataset


class Data(Dataset):
    def __init__(
        self,
        data_path: str,
        labels: Optional[list] = None,
        data_reference: Optional[pl.DataFrame | pl.LazyFrame] = None,
        temporal_settings: Optional[dict] = None,
        num_rows: Optional[int] = None,
        verbose: bool = True,
    ):
        """
        Args:
            data_path: path to the covariateData Andromeda object
            labels: a list of either 0 or 1, 1 if the patient got the outcome
            data_reference: a DataFrame with the data reference
            temporal_settings: a dictionary with the following keys:
                time_tokens: whether to insert time tokens or not
                truncation: the truncation strategy to use, only "tail" is implemented
                max_sequence_length: the maximum sequence length to use, can be "max" 
                or an integer
            num_rows: the number of patients when there are no labels. Rows are
                numbered from 1 to this number, patients without any covariates
                are kept with an empty sequence
        """
        start = time.time()
        if labels is not None and not isinstance(labels, (list, tuple)):
            labels = [labels]  # reticulate converts a single label to a scalar
        num_rows = len(labels) if labels is not None else num_rows

        data_dict = read_data(data_path, lazy=True, data_reference=data_reference)
        self.use_time = "timeId" in data_dict["data"].collect_schema().names()

        sequence_data, self.data_ref, self.time_ref = self._build_sequences(
            data_dict,
            temporal_settings=temporal_settings,
            num_rows=num_rows,
        )

        self._finalize_tensors(sequence_data, labels)

        delta = time.time() - start
        if verbose:
            print(f"Processed data in {delta:.2f} seconds")

    def _build_sequences(
        self,
        data_dict: dict[str, pl.DataFrame | pl.LazyFrame],
        temporal_settings: Optional[dict] = None,
        num_rows: Optional[int] = None,
    ) -> tuple[pl.DataFrame, pl.LazyFrame | pl.DataFrame, Optional[pl.LazyFrame]]:
        """
        Builds sequences from the data and returns a LazyFrame with sequences,
        the data reference, and optionally the time reference.
        """
        data = data_dict["data"]
        data_ref = data_dict["data_ref"]
        time_ref = data_dict["time_ref"]

        data = fill_missing_means_zero(
            data,
            data_ref=data_ref,
            with_time=self.use_time,
            num_rows=num_rows,
        )

        if self.use_time and temporal_settings and temporal_settings.get("time_tokens"):
            data, data_ref = insert_time_tokens(
                data,
                data_ref=data_ref,
                strategy="coarse",
                time_id_days=get_time_id_days(time_ref),
            )
        sequence_data = aggregate_sequences(
            data, with_time=self.use_time, num_rows=num_rows
        )
        max_len = self._get_max_sequence_length(
            sequence_data, temporal_settings=temporal_settings
        )
        self.max_sequence_length = max_len
        sequence_data = sequence_data.with_columns(
            pl.col("feature_ids")
            .list.len()
            .clip(upper_bound=max_len)
            .alias("sequence_lengths")
        )
        sequence_data = pad_prefix_all(
            sequence_data,
            max_sequence_length=max_len,
            truncation="tail",
            use_time=self.use_time,
        )

        sequence_data = sequence_data.sort(by="rowId").collect(engine="streaming")
        return sequence_data, data_ref, time_ref

    def _get_max_sequence_length(self, aggregated_data, temporal_settings):
        use_temporal_config = self.use_time and temporal_settings is not None

        if use_temporal_config and "max_sequence_length" in temporal_settings:
            max_len = temporal_settings["max_sequence_length"]
            if max_len == "max":
                # Calculate from data
                return (
                    aggregated_data.select(pl.col("feature_ids").list.len().max())
                    .collect()
                    .item()
                )
            return max_len
        else:
            return (
                aggregated_data.select(pl.col("feature_ids").list.len().max())
                .collect()
                .item()
            )

    def _finalize_tensors(self, sequence_data: pl.LazyFrame, labels: Optional[list]):
        self.data = {
            "row_ids": sequence_data["rowId"].to_torch(),
            "feature_ids": torch.as_tensor(
                sequence_data["feature_ids"]
                .list.to_array(width=self.max_sequence_length)
                .to_numpy(writable=True),
                dtype=torch.long,
            ),
            "feature_values": torch.as_tensor(
                sequence_data["feature_values"]
                .list.to_array(width=self.max_sequence_length)
                .to_numpy(writable=True),
                dtype=torch.float32,
            ),
        }
        if self.use_time:
            # +1 because time_ids don't have class token prepended later
            self.data["time_ids"] = torch.as_tensor(
                sequence_data["time_ids"]
                .list.to_array(width=self.max_sequence_length + 1)
                .to_numpy(writable=True),
                dtype=torch.long,
            )
            self.data["sequence_lengths"] = sequence_data["sequence_lengths"].to_torch()

        self.target = torch.tensor(
            labels if labels is not None else [0] * len(sequence_data), dtype=torch.float32
        )

    def fingerprint(self, chunk_rows: int = 1024) -> str:
        """
        A hash of the processed patient data, outcomes and feature mapping, so
        that an interrupted hyperparameter search resumes only on the same data.

        The tensors are hashed ``chunk_rows`` patients at a time, so that sorting
        the features adds little memory on large data. The chunk size does not
        change the result.
        """
        tensors = dict(self.data)
        tensors["target"] = self.target
        # the order of features within a patient is not guaranteed without time
        sort_features = not self.use_time

        hasher = hashlib.blake2b(digest_size=16)
        for key in sorted(tensors):
            tensor = tensors[key]
            hasher.update(f"{key}{tuple(tensor.shape)}".encode())
            if tensor.dim() == 0:
                hasher.update(tensor.numpy())
                continue
            for start in range(0, max(tensor.shape[0], 1), chunk_rows):
                chunk = tensor[start : start + chunk_rows]
                if sort_features and key in ("feature_ids", "feature_values"):
                    ids = tensors["feature_ids"][start : start + chunk_rows]
                    order = torch.argsort(ids, dim=1, stable=True)
                    chunk = torch.gather(chunk, 1, order)
                hasher.update(chunk.contiguous().numpy())

        data_ref = self.data_ref.collect()
        mapping_columns = [
            column
            for column in ("columnId", "covariateId", "conceptId", "isBinary")
            if column in data_ref.columns
        ]
        hasher.update(data_ref.select(mapping_columns).sort(mapping_columns).write_csv().encode())
        if self.time_ref is not None:
            time_ref = self.time_ref.collect()
            hasher.update(time_ref.sort(time_ref.columns).write_csv().encode())
        return hasher.hexdigest()

    def get_feature_info(self):
        feature_info = FeatureInfo(
            data_reference=self.data_ref.collect(),
            time_reference=self.time_ref.collect()
            if self.time_ref is not None
            else None,
        )
        if self.use_time:
            # +1 because timeId starts from 0
            feature_info.set_max_time_id(self.data["time_ids"].max().item() + 1)
        return feature_info

    def __len__(self):
        return self.target.size()[0]

    def __getitem__(self, item):
        batch = {
            "feature_ids": self.data["feature_ids"][
                torch.as_tensor(item, dtype=torch.long).reshape(-1)
            ],
            "time_ids": self.data["time_ids"][
                torch.as_tensor(item, dtype=torch.long).reshape(-1)
            ]
            if self.use_time
            else None,
            "feature_values": self.data["feature_values"][
                torch.as_tensor(item, dtype=torch.long).reshape(-1)
            ],
        }
        if self.use_time:
            batch["sequence_lengths"] = self.data["sequence_lengths"][
                torch.as_tensor(item, dtype=torch.long).reshape(-1)
            ]
        return [batch, self.target[item].squeeze()]


class DBReader:
    def __init__(self, db_path: str):
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        src = pathlib.Path(db_path)
        self.db_path: pathlib.Path | str = src
        self.suffix = src.suffix
        if self.suffix == "":
            # unzip into a private temporary directory, never next to db_path
            self._tmpdir = tempfile.TemporaryDirectory(prefix="dplp_db_")
            try:
                extract_dir = pathlib.Path(self._tmpdir.name)
                shutil.unpack_archive(str(src), extract_dir=extract_dir, format="zip")
                self.db_path = next(extract_dir.glob("*.duckdb"))
                self.suffix = self.db_path.suffix
            except BaseException:
                self.close()
                raise
        elif self.suffix == ".duckdb":
            # copy into a private temporary directory to avoid DuckDB lock
            # conflicts when the source database is open in R
            self._tmpdir = tempfile.TemporaryDirectory(prefix="dplp_db_")
            try:
                copied = pathlib.Path(self._tmpdir.name) / src.name
                shutil.copy2(src, copied)
                self.db_path = copied
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "DBReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def read_table(
        self, table: str, *, lazy: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        query = f"SELECT * FROM {table}"

        if self.suffix == ".duckdb":
            conn = duckdb.connect(str(self.db_path), read_only=True)
            try:
                df = conn.sql(query).pl().with_columns(
                    pl.col(pl.Decimal).cast(pl.Float64)
                )
            finally:
                conn.close()
        else:
            raise ValueError("Only .duckdb files are supported from Andromeda >= 1.0")
        return df.lazy() if lazy else df


class FeatureInfo(object):
    def __init__(
        self,
        data_reference: Optional[pl.DataFrame] = None,
        time_reference: Optional[pl.DataFrame] = None,
        *,
        vocabulary_size: Optional[int] = None,
        numerical_feature_ids: Optional[list[int]] = None,
        max_time_id: Optional[int] = None,
    ):
        self.data_reference = data_reference
        self.time_reference = time_reference
        self.max_time_id = max_time_id
        self._vocabulary_size = (
            None if vocabulary_size is None else int(vocabulary_size)
        )
        self._numerical_feature_ids = (
            None
            if numerical_feature_ids is None
            else [int(i) for i in numerical_feature_ids]
        )

    def get_vocabulary_size(self) -> int:
        vocab_size = getattr(self, "_vocabulary_size", None)
        if vocab_size is not None:
            return vocab_size
        return int(self.data_reference.select("columnId").max().item())

    def get_numerical_feature_ids(self) -> torch.Tensor:
        num_ids = getattr(self, "_numerical_feature_ids", None)
        if num_ids is not None:
            return torch.tensor(num_ids, dtype=torch.long)
        return (
            self.data_reference.filter(pl.col("isBinary") == "N")
            .select("columnId")
            .sort("columnId")
            .to_torch()
            .squeeze(1)
        )

    def get_max_time_id(self):
        return self.max_time_id

    def set_max_time_id(self, max_time_id: int):
        self.max_time_id = max_time_id

    def to_dict(self) -> dict:
        return {
            "vocabulary_size": int(self.get_vocabulary_size()),
            "numerical_feature_ids": [
                int(i) for i in self.get_numerical_feature_ids().tolist()
            ],
            "max_time_id": (
                None if self.max_time_id is None else int(self.max_time_id)
            ),
        }

    @classmethod
    def from_dict(cls, spec: dict) -> "FeatureInfo":
        return cls(
            data_reference=None,
            time_reference=None,
            vocabulary_size=int(spec["vocabulary_size"]),
            numerical_feature_ids=[int(i) for i in spec["numerical_feature_ids"]],
            max_time_id=(
                None if spec.get("max_time_id") is None else int(spec["max_time_id"])
            ),
        )


def read_data(
    path: str, lazy: bool = True, data_reference: Optional[pl.DataFrame] = None
) -> dict[str, pl.DataFrame | pl.LazyFrame]:
    """
    Reads the data from the given path and returns a dict of
    lazy polars dataframes.
    """
    with DBReader(path) as reader:
        # analysisId can be stored as an integer or a double, for example after a
        # saved model's covariate reference is read back from CSV, and polars only
        # joins keys of the same type
        analysis_ref = reader.read_table("analysisRef", lazy=lazy).with_columns(
            pl.col("analysisId").cast(pl.Int64)
        )
        if data_reference is None:
            data_ref = reader.read_table("covariateRef", lazy=lazy)
        else:
            data_ref = data_reference.lazy()
        data_ref = (
            data_ref.with_columns(
                pl.col("analysisId").cast(pl.Int64),
                pl.col("columnId").cast(pl.Int32),
            )
            .join(analysis_ref, on="analysisId")
            .select(pl.all().exclude("collisions"))
        )
        data = reader.read_table("covariates", lazy=lazy)
        # check if there is a timeId column in data
        time = "timeId" in data.collect_schema().names()
        if time:
            time_ref = reader.read_table("timeRef", lazy=lazy)
        else:
            time_ref = None

    return {"data": data, "data_ref": data_ref, "time_ref": time_ref if time else None}


def get_all_rows(
    data: pl.LazyFrame, num_rows: Optional[int] = None, check: bool = True
) -> pl.LazyFrame:
    """
    Gets the zero-indexed rowIds of all patients, which are also the patients
    without any covariates if the total number of patients is known.

    With check, covariates that refer to rows beyond num_rows are an error. The
    check collects data, so it is done once, on the covariates as read.
    """
    if num_rows is None:
        return data.select("rowId").unique()
    largest_row = data.select(pl.col("rowId").max()).collect().item() if check else None
    if largest_row is not None and largest_row >= num_rows:
        raise ValueError(
            f"Covariates refer to row {largest_row + 1} but there are only "
            f"{num_rows} patients"
        )
    row_type = data.collect_schema()["rowId"]
    return pl.LazyFrame({"rowId": pl.int_range(num_rows, eager=True).cast(row_type)})


def fill_missing_means_zero(
    data: pl.LazyFrame,
    data_ref: pl.LazyFrame,
    with_time: bool = False,
    num_rows: Optional[int] = None,
) -> pl.LazyFrame:
    """
    Fills the missing values in the data with 0.0 for features that have
    missingMeansZero set to 'Y' in the data reference and missing values.
    """
    missing_means_zero = data_ref.filter(pl.col("missingMeansZero") == "Y").select(
        "columnId"
    )
    columns = ["rowId", "columnId", "covariateValue"]
    if with_time:
        data = data.with_columns(pl.col("timeId").cast(pl.Int32))
        columns.append("timeId")
    data = data.select(columns).with_columns(
        pl.col("rowId") - 1  # Convert R rowId to Python rowId (0-indexed)
    )
    missing_means_zero_columns = missing_means_zero.collect()["columnId"].to_list()
    all_rows = get_all_rows(data, num_rows)
    all_pairs = all_rows.join(missing_means_zero, how="cross")
    zero_filled = (
        data.filter(pl.col("columnId").is_in(missing_means_zero_columns))
        .join(all_pairs, on=["rowId", "columnId"], how="right")
        .with_columns(pl.col("covariateValue").fill_null(0.0))
        .select(columns)
    )
    remaining = data.filter(pl.col("columnId").is_in(missing_means_zero_columns).not_())
    sort_columns = ["rowId", "columnId"]
    if with_time:
        sort_columns.append("timeId")
    return pl.concat([zero_filled, remaining]).sort(sort_columns)


def aggregate_sequences(
    data: pl.LazyFrame,
    with_time: bool = False,
    num_rows: Optional[int] = None,
) -> pl.LazyFrame:
    """
    Groups the data by rowId and creates lists of feature_ids, feature_values,
    and optionally time_ids.
    """
    aggs = [
        (
            pl.col("columnId").sort_by(["timeId", "columnId"])
            if with_time
            else pl.col("columnId")
        ).alias("feature_ids"),
        (
            pl.col("covariateValue").sort_by(["timeId", "columnId"])
            if with_time
            else pl.col("covariateValue")
        ).alias("feature_values"),
    ]
    if with_time:
        data = data.with_columns(pl.col("timeId").fill_null(0).cast(pl.Int32))
        aggs.append(pl.col("timeId").sort_by(["timeId", "columnId"]).alias("time_ids"))
    grouped = data.group_by("rowId").agg(*aggs)
    # fill_missing_means_zero has already checked the rows
    all_rows = get_all_rows(data, num_rows, check=False)
    return all_rows.join(grouped, on="rowId", how="left").with_columns(
        pl.col("feature_ids").fill_null(pl.lit([0], dtype=pl.List(pl.Int32))),
        pl.col("feature_values").fill_null(pl.lit([], dtype=pl.List(pl.Float32))),
        *(
            [pl.col("time_ids").fill_null(pl.lit([0], dtype=pl.List(pl.Int32)))]
            if with_time
            else []
        ),
    )


def prefix_and_pad_expr(
    expr: pl.Expr,
    max_sequence_length: int,
    pad_value: float = 0.0,
    prefix: Optional[Sequence] = None,
) -> pl.Expr:
    """
    Prefix and pad
    """
    padded = pad_truncate_expr(
        expr, max_sequence_length=max_sequence_length, pad_value=pad_value
    )
    if prefix is None:
        return padded

    total_length = len(prefix) + max_sequence_length
    padded = pl.concat_list(pl.lit(prefix), padded).list.slice(0, total_length)
    return padded


def pad_truncate_expr(
    expr: pl.Expr, max_sequence_length: int, pad_value: Union[float, int] = 0
) -> pl.Expr:
    """
    Given a List-typed Expr, extend it with "pad_value" up to "max_sequence_length"
    and then slice it to that length.
    """
    return expr.list.eval(
        pl.element()
        .extend_constant(pad_value, max_sequence_length)
        .slice(0, max_sequence_length)
    )


def pad_prefix_all(
    lf: pl.LazyFrame,
    *,
    max_sequence_length: int,
    truncation: str = "tail",
    use_time: bool = False,
) -> pl.LazyFrame:
    if truncation != "tail":
        raise NotImplementedError("Only 'tail' truncation is implemented")

    rules = {
        "feature_ids": dict(pad_value=0, prefix=None),
        "feature_values": dict(pad_value=0.0, prefix=None),
    }
    if use_time:
        rules["time_ids"] = dict(pad_value=0, prefix=[0])

    exprs = [
        prefix_and_pad_expr(
            pl.col(col),
            max_sequence_length=max_sequence_length,
            **params,
        ).alias(col)
        for col, params in rules.items()
    ]
    return lf.with_columns(exprs)


DAYS_PER_TIME_PART = {
    "day": 1.0,
    "week": 7.0,
    "month": 30.4375,
    "quarter": 91.3125,
    "year": 365.25,
}


def get_time_id_days(time_ref: Optional[pl.LazyFrame]) -> float | pl.LazyFrame:
    """
    Gets how timeIds translate to days, which is what time tokens need to bucket
    the gaps between events.

    Temporal sequence covariates have a timeRef with a fixed timePart and
    timeInterval, giving the length in days of one timeId step. Temporal
    covariates with explicit time windows have a timeRef with the startDay of
    each timeId, returned as a frame with columns timeId and _day.
    """
    columns = [] if time_ref is None else time_ref.collect_schema().names()
    if "timePart" not in columns or "timeInterval" not in columns:
        if "timeId" in columns and "startDay" in columns:
            return time_ref.select(
                pl.col("timeId"), pl.col("startDay").cast(pl.Float64).alias("_day")
            )
        raise ValueError(
            "Time tokens require a timeRef table with either timePart and "
            "timeInterval, or timeId and startDay. Set timeTokens = FALSE for "
            "covariates without a usable time unit."
        )
    units = time_ref.select("timePart", "timeInterval").unique().collect()
    if units.height != 1:
        raise ValueError("Time tokens require a single timePart and timeInterval")
    time_part = str(units["timePart"].item()).strip().lower()
    time_interval = units["timeInterval"].item()
    if time_part not in DAYS_PER_TIME_PART or not time_interval or time_interval <= 0:
        raise ValueError(
            f"Time tokens do not support timePart '{time_part}' with "
            f"timeInterval {time_interval}"
        )
    return DAYS_PER_TIME_PART[time_part] * float(time_interval)


def insert_time_tokens(
    data: pl.LazyFrame,
    data_ref: pl.LazyFrame,
    strategy: str,
    time_id_days: float | pl.LazyFrame = 1.0,
) -> tuple[LazyFrame, LazyFrame]:
    if strategy not in ["coarse", "fine"]:
        raise ValueError(
            "Invalid strategy for time tokens. Use 'coarse' or 'fine'."
            "You provided: " + strategy
        )

    offset = get_offset(data_ref)
    if isinstance(time_id_days, (pl.LazyFrame, pl.DataFrame)):
        # the start day of each time window
        time_id_type = data.collect_schema()["timeId"]
        data = data.join(
            time_id_days.lazy().with_columns(pl.col("timeId").cast(time_id_type)),
            on="timeId",
            how="left",
        )
        day = pl.col("_day")
    else:
        day = pl.col("timeId").cast(pl.Float64) * float(time_id_days)
    data = data.sort(["rowId", "timeId"]).with_columns(
        [
            pl.cum_count("rowId").cast(pl.Float64).alias("_pos"),  # 0,1,2…
            (day - day.shift(1).over("rowId")).fill_null(0).alias("_delta"),  # δt (days)
        ]
    )
    delta = pl.col("_delta")

    token_number_expr = (
        pl.when(delta < 28)
        .then(delta // 7)  # W0-W3  → 0-3
        .when(delta < 365)
        .then(4 + ((delta - 28) // 30))  # M1-M11 → 5-15
        .otherwise(pl.lit(15))  # LT     → 15
    ).cast(pl.Int32)

    token_feature_id_expr = pl.lit(offset) + token_number_expr

    # create time tokens
    tokens = (
        data.filter(delta > 0)  # no token before first visit
        .with_columns(
            [
                token_feature_id_expr.alias("columnId"),
                pl.lit(0.0).alias("covariateValue"),  # ← your call, keep or change
                (pl.col("_pos") - 0.5).alias("_pos"),
                # ensures token sorts *before*
            ]
        )
        .select("rowId", "columnId", "covariateValue", "timeId", "_pos")
    )
    final_columns = ["rowId", "columnId", "covariateValue", "timeId", "_pos"]
    data_aug = (
        pl.concat([data.select(final_columns), tokens.select(final_columns)])
        .sort(["rowId", "_pos"])
        .drop("_pos")
    )
    data_ref_aug = augment_data_reference(data_ref, offset=offset, strategy=strategy)
    return data_aug, data_ref_aug


def augment_data_reference(data_ref, strategy, offset) -> pl.LazyFrame:
    if strategy == "coarse":
        token_str = (
            ["W0", "W1", "W2", "W3"]  # 0‥3
            + [f"M{i}" for i in range(1, 12)]  # 4‥14
            + ["LT"]  # 15
        )
    else:
        raise NotImplementedError(
            "Only 'coarse' strategy is implemented for time tokens"
        )

    extra_rows = pl.DataFrame(
        {
            "columnId": [offset + i for i in range(len(token_str))],
            "covariateName": token_str,
        },
        schema_overrides={"columnId": pl.Int32, "covariateName": pl.Utf8},
    )
    data_ref_schema = data_ref.collect_schema()
    extra_lazy = (
        extra_rows.lazy()
        .with_columns(
            [
                *(
                    pl.lit(None).cast(dtype).alias(col)
                    for col, dtype in data_ref_schema.items()
                    if col not in extra_rows.columns
                )
            ]
        )
        .select(data_ref_schema.keys())  # same order
    )
    data_ref_aug = pl.concat([data_ref, extra_lazy])
    return data_ref_aug


def get_offset(data_ref: pl.LazyFrame) -> int:
    """
    Get the offset for the time tokens based on the maximum columnId in the data reference.
    """
    return data_ref.select(pl.col("columnId")).max().collect().item() + 1
