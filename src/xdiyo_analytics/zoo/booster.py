"""Fresh fold-specific native XGBoost training for the frozen development study."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


@dataclass
class ZooBooster:
    contract: dict
    retune: bool = False

    def fit(self, context):
        import xgboost as xgb

        if xgb.__version__ != self.contract["xgboost"]:
            raise ValueError(
                f"Euro13 v1 requires XGBoost {self.contract['xgboost']}; installed {xgb.__version__}"
            )
        season = context.fold_metadata.get("test_season")
        (receipt,) = [f for f in self.contract["folds"] if f["test_season"] == season]
        if len(context.X) != receipt["train_rows"]:
            raise ValueError(
                f"{season} training population differs from the saved winner"
            )
        params = receipt["booster_params"]
        rounds = receipt["num_boost_round"]
        if self.retune:
            inner = context.fold_metadata["inner_train"]
            valid = context.fold_metadata["validation"]
            selected = self.contract["median_impute_columns"]
            self.imputer = SimpleImputer(
                strategy="median", keep_empty_features=True
            ).fit(context.X.loc[inner, selected])
            y = context.y["hda"].map({"H": 0, "D": 1, "A": 2})
            train = xgb.QuantileDMatrix(
                self.matrix(context.X.loc[inner]), label=y.loc[inner], nthread=1
            )
            validation = xgb.QuantileDMatrix(
                self.matrix(context.X.loc[valid]),
                label=y.loc[valid],
                nthread=1,
                ref=train,
            )
            tuning = self.contract["tuning"]
            checkpoints = tuning["num_boost_round_checkpoints"]
            scores = []
            for index, setting in enumerate(tuning["grid"]):
                evaluations = {}
                xgb.train(
                    params | setting,
                    train,
                    num_boost_round=max(checkpoints),
                    evals=[(validation, "validation")],
                    evals_result=evaluations,
                    verbose_eval=False,
                )
                scores.extend(
                    (evaluations["validation"]["mlogloss"][n - 1], n, index)
                    for n in checkpoints
                )
            loss, rounds, index = min(scores)
            params = params | tuning["grid"][index]
            self.selection_ = {
                "validation_log_loss": loss,
                "num_boost_round": rounds,
                "grid_index": index,
            }
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer.fit(context.X[self.contract["median_impute_columns"]])
        x = self.matrix(context.X)
        labels = context.y["hda"].map({"H": 0, "D": 1, "A": 2})
        if labels.isna().any():
            raise ValueError("Euro13 training requires complete H/D/A labels")
        train = xgb.QuantileDMatrix(x, label=labels.to_numpy(), nthread=1)
        self.model = xgb.train(params, train, num_boost_round=rounds)

    def matrix(self, x):
        columns = self.contract["columns"]
        if list(x.columns) != columns:
            raise ValueError("Euro13 prediction columns differ from fitted order")
        transformed = x.to_numpy(dtype=float, copy=True)
        selected = self.contract["median_impute_columns"]
        transformed[:, x.columns.get_indexer(selected)] = self.imputer.transform(
            x[selected]
        )
        return np.ascontiguousarray(transformed, dtype=np.float32)

    def predict(self, context):
        probabilities = self.model.inplace_predict(self.matrix(context.X))
        columns = pd.MultiIndex.from_product(
            [["hda"], list("HDA")], names=["target", "class"]
        )
        return {
            "predict_proba": pd.DataFrame(
                probabilities, index=context.X.index, columns=columns
            )
        }
