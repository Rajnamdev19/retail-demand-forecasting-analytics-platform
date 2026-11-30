"""Tests for the transformer the notebook trains and the API serves.

The focus is the two things that would silently break a forecast: an aggregate
learned from data the model should not have seen, and an unseen store or item
producing NaN instead of a sensible fallback.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline_lib import (
    AGGREGATE_FEATURES,
    COLD_START_FALLBACK,
    DATE_COLUMN,
    TEST_END_DATE,
    TEST_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    DateGroupedExpandingWindowSplit,
    FeatureEngineer,
    create_calendar_features,
    evaluate_forecast,
    seasonal_naive_forecast,
    smape,
    verify_model_artifacts,
    verify_training_dataset,
)


def make_frame(days: int = 60, stores=(1, 2), items=(1, 2)) -> pd.DataFrame:
    """A small but structurally faithful panel: every (store, item) x every day."""
    dates = pd.date_range("2017-01-01", periods=days, freq="D")
    rows = []
    for d in dates:
        for s in stores:
            for i in items:
                # Level depends on the entity, shape depends on the weekday -
                # the same structure the real data has.
                rows.append({DATE_COLUMN: d, "store": s, "item": i,
                             "sales": 10 * s + i + (d.dayofweek >= 5) * 5})
    return pd.DataFrame(rows)


class TestTrainingDatasetVerification:
    def test_rejects_missing_training_dataset(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Required training dataset is missing"):
            verify_training_dataset(tmp_path / "missing.csv")

    def test_rejects_training_dataset_hash_mismatch(self, tmp_path):
        dataset = tmp_path / "train.csv"
        dataset.write_bytes(b"unexpected dataset contents")

        with pytest.raises(ValueError, match="Training dataset SHA-256 mismatch"):
            verify_training_dataset(dataset)


class TestModelArtifactVerification:
    def test_requires_all_stage6_artifacts(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Required Stage 6 model artifacts"):
            verify_model_artifacts(
                tmp_path / "pipeline.joblib",
                tmp_path / "features.joblib",
                tmp_path / "metadata.json",
            )

    def test_rejects_artifact_hash_mismatch(self, tmp_path):
        import hashlib
        import json

        pipeline = tmp_path / "pipeline.joblib"
        features = tmp_path / "features.joblib"
        metadata = tmp_path / "metadata.json"
        pipeline.write_bytes(b"pipeline")
        features.write_bytes(b"features")
        metadata.write_text(
            json.dumps(
                {
                    "best_model": "LightGBM",
                    "provenance": {
                        "model_artifacts": {
                            "pipeline": {"sha256": hashlib.sha256(b"wrong").hexdigest()},
                            "feature_names": {
                                "sha256": hashlib.sha256(b"features").hexdigest()
                            },
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_model_artifacts(pipeline, features, metadata)

    def test_rejects_legacy_model_family_metadata(self, tmp_path):
        import hashlib
        import json

        pipeline = tmp_path / "pipeline.joblib"
        features = tmp_path / "features.joblib"
        metadata = tmp_path / "metadata.json"
        pipeline.write_bytes(b"pipeline")
        features.write_bytes(b"features")
        metadata.write_text(
            json.dumps(
                {
                    "best_model": "XGBoost",
                    "provenance": {
                        "model_artifacts": {
                            "pipeline": {"sha256": hashlib.sha256(b"pipeline").hexdigest()},
                            "feature_names": {
                                "sha256": hashlib.sha256(b"features").hexdigest()
                            },
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="does not identify the Stage 6 LightGBM champion"):
            verify_model_artifacts(pipeline, features, metadata)


class TestCalendarFeatures:
    def test_creates_expected_columns(self):
        out = create_calendar_features(make_frame(7))
        for col in ("year", "month", "day", "dayofweek", "dayofyear", "weekofyear",
                    "is_weekend", "is_month_start", "is_month_end",
                    "month_sin", "month_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
            assert col in out.columns

    def test_cyclical_encoding_wraps_around(self):
        """December must sit next to January, not at the opposite end."""
        df = pd.DataFrame({DATE_COLUMN: pd.to_datetime(["2017-12-31", "2018-01-01"]),
                           "store": [1, 1], "item": [1, 1]})
        out = create_calendar_features(df)
        dec, jan = out.iloc[0], out.iloc[1]
        gap = np.hypot(dec["month_sin"] - jan["month_sin"], dec["month_cos"] - jan["month_cos"])
        # One month apart on the unit circle is 2*sin(pi/12) ~= 0.52
        assert gap < 0.6

    def test_weekend_flag(self):
        out = create_calendar_features(pd.DataFrame({
            DATE_COLUMN: pd.to_datetime(["2017-01-07", "2017-01-09"]),  # Sat, Mon
            "store": [1, 1], "item": [1, 1]}))
        assert out["is_weekend"].tolist() == [1, 0]


class TestFeatureEngineer:
    def test_requires_y_to_fit(self):
        """The aggregates are means of sales - without y there is nothing to learn."""
        df = make_frame()
        with pytest.raises(ValueError, match="requires y"):
            FeatureEngineer().fit(df[[DATE_COLUMN, "store", "item"]])

    def test_requires_entity_columns(self):
        df = make_frame()
        with pytest.raises(ValueError, match="store"):
            FeatureEngineer().fit(df[[DATE_COLUMN, "item"]], df["sales"])

    def test_aggregates_come_from_fit_data_only(self):
        """Fitting on early data then transforming later data must not update the
        statistics - that is the leak time-series CV exists to prevent."""
        df = make_frame(days=60)
        early = df[df[DATE_COLUMN] < "2017-02-01"]
        late = df[df[DATE_COLUMN] >= "2017-02-01"].copy()
        late["sales"] = late["sales"] * 100  # a demand explosion the model must not see

        fe = FeatureEngineer().fit(early[[DATE_COLUMN, "store", "item"]], early["sales"])
        learned = fe.global_mean_
        fe.transform(late[[DATE_COLUMN, "store", "item"]])
        assert fe.global_mean_ == learned
        assert learned < early["sales"].max() * 2

    def test_unseen_entity_falls_back_to_global_mean(self):
        df = make_frame()
        fe = FeatureEngineer().fit(df[[DATE_COLUMN, "store", "item"]], df["sales"])
        unseen = pd.DataFrame({DATE_COLUMN: pd.to_datetime(["2018-06-01"]),
                               "store": [99], "item": [999]})
        out = fe.transform(unseen)
        assert out[AGGREGATE_FEATURES].notna().all().all()
        assert out["store_item_mean"].iloc[0] == pytest.approx(fe.global_mean_)

    def test_row_order_and_index_preserved(self):
        """transform() merges four times; merges reorder rows unless handled."""
        df = make_frame(days=10)
        X = df[[DATE_COLUMN, "store", "item"]].sample(frac=1, random_state=0)
        fe = FeatureEngineer().fit(df[[DATE_COLUMN, "store", "item"]], df["sales"])
        out = fe.transform(X)
        assert list(out.index) == list(X.index)
        assert out["store"].tolist() == X["store"].tolist()

    def test_future_dates_work(self):
        """A forecast request is always for a date after training ended."""
        df = make_frame()
        fe = FeatureEngineer().fit(df[[DATE_COLUMN, "store", "item"]], df["sales"])
        future = pd.DataFrame({DATE_COLUMN: pd.to_datetime(["2030-12-25"]),
                               "store": [1], "item": [1]})
        out = fe.transform(future)
        assert out.notna().all().all()

    def test_feature_names_out_matches_transform(self):
        df = make_frame(days=5)
        X = df[[DATE_COLUMN, "store", "item"]]
        fe = FeatureEngineer().fit(X, df["sales"])
        assert list(fe.get_feature_names_out()) == list(fe.transform(X).columns)

    def test_fit_transform_uses_only_strictly_earlier_dates(self):
        df = make_frame(days=3, stores=(1,), items=(1,))
        df["sales"] = [10.0, 20.0, 900.0]

        out = FeatureEngineer().fit_transform(
            df[[DATE_COLUMN, "store", "item"]], df["sales"]
        )

        assert out["store_item_mean"].tolist() == pytest.approx([0.0, 10.0, 15.0])

    def test_same_date_targets_do_not_change_that_dates_features(self):
        df = make_frame(days=2)
        X = df[[DATE_COLUMN, "store", "item"]]
        original_sales = df["sales"].to_numpy()
        changed_sales = original_sales.copy()
        changed_sales[4:] += 10_000

        original = FeatureEngineer().fit_transform(X, original_sales)
        changed = FeatureEngineer().fit_transform(X, changed_sales)
        second_date = df[DATE_COLUMN].eq(df[DATE_COLUMN].unique()[1])

        pd.testing.assert_frame_equal(
            original.loc[second_date, AGGREGATE_FEATURES].reset_index(drop=True),
            changed.loc[second_date, AGGREGATE_FEATURES].reset_index(drop=True),
        )

    def test_future_targets_do_not_change_earlier_training_features(self):
        df = make_frame(days=4, stores=(1,), items=(1,))
        X = df[[DATE_COLUMN, "store", "item"]]
        changed_sales = df["sales"].to_numpy().copy()
        changed_sales[2:] += 50_000

        original = FeatureEngineer().fit_transform(X, df["sales"])
        changed = FeatureEngineer().fit_transform(X, changed_sales)

        pd.testing.assert_frame_equal(
            original.iloc[:2][AGGREGATE_FEATURES].reset_index(drop=True),
            changed.iloc[:2][AGGREGATE_FEATURES].reset_index(drop=True),
        )

    def test_first_training_date_uses_deterministic_cold_start(self):
        df = make_frame(days=2)
        out = FeatureEngineer().fit_transform(
            df[[DATE_COLUMN, "store", "item"]], df["sales"]
        )
        first_date = df[DATE_COLUMN].eq(df[DATE_COLUMN].min())

        assert (out.loc[first_date, AGGREGATE_FEATURES] == COLD_START_FALLBACK).all().all()

    def test_cold_start_fallback_does_not_use_future_targets(self):
        df = pd.DataFrame(
            {
                DATE_COLUMN: pd.to_datetime(
                    ["2017-01-01", "2017-01-02", "2017-01-03"]
                ),
                "store": [1, 99, 1],
                "item": [1, 99, 1],
                "sales": [10.0, 100.0, 1_000.0],
            }
        )
        changed_sales = df["sales"].to_numpy().copy()
        changed_sales[2] = 1_000_000.0
        X = df[[DATE_COLUMN, "store", "item"]]

        original = FeatureEngineer().fit_transform(X, df["sales"])
        changed = FeatureEngineer().fit_transform(X, changed_sales)

        assert original.loc[1, AGGREGATE_FEATURES].tolist() == pytest.approx([10.0] * 4)
        assert changed.loc[1, AGGREGATE_FEATURES].tolist() == pytest.approx([10.0] * 4)

    def test_row_order_and_index_are_preserved_by_fit_transform(self):
        df = make_frame(days=5)
        X = df[[DATE_COLUMN, "store", "item"]].sample(frac=1, random_state=4)
        y = df.loc[X.index, "sales"]

        out = FeatureEngineer().fit_transform(X, y)

        assert out.index.equals(X.index)
        assert out[["store", "item"]].to_numpy().tolist() == X[["store", "item"]].to_numpy().tolist()


class TestSmape:
    def test_perfect_forecast_is_zero(self):
        assert smape([10, 20, 30], [10, 20, 30]) == 0.0

    def test_both_zero_contributes_zero_not_nan(self):
        """0/0 would be NaN; the metric has to treat it as a perfect call."""
        assert smape([0, 10], [0, 10]) == 0.0

    def test_is_symmetric(self):
        assert smape([10], [20]) == pytest.approx(smape([20], [10]))

    def test_bounded_at_200(self):
        assert smape([10], [0]) == pytest.approx(200.0)


def make_full_cv_panel() -> pd.DataFrame:
    dates = pd.date_range("2013-01-01", "2017-06-30", freq="D")
    stores = np.repeat(np.arange(1, 11), 50)
    items = np.tile(np.arange(1, 51), 10)
    return pd.DataFrame(
        {
            DATE_COLUMN: np.repeat(dates.to_numpy(), 500),
            "store": np.tile(stores, len(dates)),
            "item": np.tile(items, len(dates)),
        }
    )


class TestDateGroupedExpandingWindowSplit:
    def test_exact_folds_have_complete_90_day_validation_windows(self):
        X = make_full_cv_panel()
        splits = list(DateGroupedExpandingWindowSplit().split(X))
        expected = (
            ("2013-01-01", "2016-10-03", "2016-10-04", "2017-01-01"),
            ("2013-01-01", "2017-01-01", "2017-01-02", "2017-04-01"),
            ("2013-01-01", "2017-04-01", "2017-04-02", "2017-06-30"),
        )

        assert len(splits) == 3
        previous_validation = set()
        for (train_indices, validation_indices), bounds in zip(
            splits, expected, strict=True
        ):
            train_start, train_end, validation_start, validation_end = bounds
            train_dates = pd.DatetimeIndex(
                X.iloc[train_indices][DATE_COLUMN].unique()
            ).sort_values()
            validation = X.iloc[validation_indices]
            validation_dates = pd.DatetimeIndex(
                validation[DATE_COLUMN].unique()
            ).sort_values()

            assert train_dates.min() == pd.Timestamp(train_start)
            assert train_dates.max() == pd.Timestamp(train_end)
            assert validation_dates.equals(
                pd.date_range(validation_start, validation_end, freq="D")
            )
            assert len(validation_dates) == 90
            assert validation.groupby(DATE_COLUMN).size().eq(500).all()
            if previous_validation:
                assert previous_validation.issubset(set(train_dates))
            previous_validation.update(validation_dates)

    def test_rejects_incomplete_daily_panel(self):
        X = make_full_cv_panel().iloc[:-1]

        with pytest.raises(ValueError, match="exactly 500 rows"):
            list(DateGroupedExpandingWindowSplit().split(X))


class TestForecastWorkflowHelpers:
    def test_original_validation_and_test_windows_remain_92_days(self):
        assert len(pd.date_range(VAL_START_DATE, VAL_END_DATE, freq="D")) == 92
        assert len(pd.date_range(TEST_START_DATE, TEST_END_DATE, freq="D")) == 92

    def test_weekly_naive_formula_uses_only_origin_available_values(self):
        dates = pd.date_range("2018-01-01", "2018-01-20", freq="D")
        history = pd.DataFrame(
            {DATE_COLUMN: dates, "store": 1, "item": 1, "sales": np.arange(1, 21)}
        )
        forecast_rows = pd.DataFrame(
            {
                DATE_COLUMN: pd.date_range("2018-01-11", periods=8, freq="D"),
                "store": 1,
                "item": 1,
            },
            index=np.arange(20, 28),
        )

        forecast = seasonal_naive_forecast(
            history, forecast_rows, "2018-01-10", season_length=7
        )

        assert forecast.index.equals(forecast_rows.index)
        assert forecast.iloc[0] == 4.0
        assert forecast.iloc[6] == 10.0
        assert forecast.iloc[7] == 4.0

    def test_364_day_naive_and_missing_source_fallback(self):
        history = pd.DataFrame(
            {
                DATE_COLUMN: pd.to_datetime(["2017-01-02"]),
                "store": [1],
                "item": [1],
                "sales": [42.0],
            }
        )
        forecast_rows = pd.DataFrame(
            {
                DATE_COLUMN: pd.to_datetime(["2018-01-01", "2018-01-02"]),
                "store": [1, 2],
                "item": [1, 2],
            }
        )

        forecast = seasonal_naive_forecast(
            history, forecast_rows, "2017-12-31", season_length=364
        )

        assert forecast.tolist() == [42.0, COLD_START_FALLBACK]

    def test_evaluation_reports_required_segments_and_metrics(self):
        origin = pd.Timestamp("2017-06-30")
        context = pd.DataFrame(
            {
                DATE_COLUMN: [origin + pd.Timedelta(days=day) for day in (1, 8, 35, 60)],
                "store": [1, 1, 2, 2],
                "item": [1, 2, 1, 2],
            }
        )
        actual = np.array([10.0, 20.0, 30.0, 40.0])
        prediction = np.array([12.0, 18.0, 33.0, 35.0])

        result = evaluate_forecast(actual, prediction, context, origin)

        assert set(result["segment"]) == {
            "overall", "horizon", "store", "item", "store_item", "month", "weekday"
        }
        overall = result.loc[result["segment"].eq("overall")].iloc[0]
        assert overall["mae"] == pytest.approx(3.0)
        assert overall["rmse"] == pytest.approx(np.sqrt(10.5))
        assert overall["smape"] == pytest.approx(smape(actual, prediction))
        assert set(result.loc[result["segment"].eq("horizon"), "horizon_bucket"]) == {
            "1-7", "8-30", "31-60"
        }

    def test_horizon_bucket_boundaries_and_complete_92_day_coverage(self):
        origin = pd.Timestamp("2017-06-30")
        boundaries = {
            7: "1-7",
            8: "8-30",
            30: "8-30",
            31: "31-60",
            60: "31-60",
            61: "61-90",
            90: "61-90",
            91: "91-92",
            92: "91-92",
        }

        for day, expected_bucket in boundaries.items():
            context = pd.DataFrame(
                {
                    DATE_COLUMN: [origin + pd.Timedelta(days=day)],
                    "store": [1],
                    "item": [1],
                }
            )
            result = evaluate_forecast([10.0], [12.0], context, origin)
            horizon_rows = result.loc[result["segment"].eq("horizon")]
            assert horizon_rows["horizon_bucket"].tolist() == [expected_bucket]

        context = pd.DataFrame(
            {
                DATE_COLUMN: pd.date_range(
                    origin + pd.Timedelta(days=1), periods=92, freq="D"
                ),
                "store": 1,
                "item": 1,
            }
        )
        result = evaluate_forecast(
            np.ones(92), np.ones(92), context, origin
        )
        horizon_rows = result.loc[result["segment"].eq("horizon")]

        assert dict(
            zip(
                horizon_rows["horizon_bucket"],
                horizon_rows["n_observations"],
                strict=True,
            )
        ) == {
            "1-7": 7,
            "8-30": 23,
            "31-60": 30,
            "61-90": 30,
            "91-92": 2,
        }
        assert horizon_rows["n_observations"].sum() == 92
