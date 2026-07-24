import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineering(BaseEstimator, TransformerMixin):

    def _create_bins(self, series):

        bins = np.quantile(
            series.dropna(),
            [0, 0.25, 0.50, 0.75, 1.0]
        )
    
        bins = np.unique(bins)
    
        if len(bins) < 2:
            min_value = series.min()
            max_value = series.max()
    
            if min_value == max_value:
                bins = [
                    min_value - 1,
                    max_value + 1
                ]
            else:
                bins = [
                    min_value,
                    max_value
                ]
    
        return bins
    
    def fit(self, X, y=None):

        X = X.copy()
    
        self.income_bins_ = self._create_bins(
            X["income_annum"]
        )
    
        self.loan_bins_ = self._create_bins(
            X["loan_amount"]
        )
    
        return self


    def transform(self, X):

        X = X.copy()

        # =====================================
        # Feature Engineering
        # =====================================

        X["total_assets"] = (
            X["residential_assets_value"]
            + X["commercial_assets_value"]
            + X["luxury_assets_value"]
            + X["bank_asset_value"]
        )

        X["Debt_to_Income"] = (
            X["loan_amount"]
            / X["income_annum"].replace(0, 1)
        )

        X["loan_to_assets"] = (
            X["loan_amount"]
            / X["total_assets"].replace(0, 1)
        )

        X["net_worth"] = (
            X["total_assets"]
            - X["loan_amount"]
        )

        X["assets_income_ratio"] = (
            X["total_assets"]
            / X["income_annum"].replace(0, 1)
        )

        X["loan_per_dependent"] = (
            X["loan_amount"]
            / X["no_of_dependents"].replace(0, 1)
        )

        X["income_per_dependent"] = (
            X["income_annum"]
            / X["no_of_dependents"].replace(0, 1)
        )

        X["assets_per_dependent"] = (
            X["total_assets"]
            / X["no_of_dependents"].replace(0, 1)
        )

        # =====================================
        # Annual payment
        # =====================================

        X["annual_payment"] = (
            X["loan_amount"]
            / X["loan_term"].replace(0, 1)
        )

        X["payment_burden"] = (
            X["annual_payment"]
            / X["income_annum"].replace(0, 1)
        )

        # =====================================
        # CIBIL category
        # =====================================

        X["cibil_category"] = pd.cut(
            X["cibil_score"],
            bins=[0, 550, 650, 750, 900],
            labels=[
                "Poor",
                "Fair",
                "Good",
                "Excellent"
            ],
            include_lowest=True
        )

        # =====================================
        # Income category
        # Usar bins aprendidos en FIT
        # =====================================

        X["income_category"] = pd.cut(
            X["income_annum"],
            bins=self.income_bins_,
            labels=[
                "Low",
                "Medium",
                "High",
                "Very High"
            ],
            include_lowest=True
        )

        # =====================================
        # Loan category
        # =====================================

        X["loan_category"] = pd.cut(
            X["loan_amount"],
            bins=self.loan_bins_,
            labels=[
                "Small",
                "Medium",
                "Large",
                "Very Large"
            ],
            include_lowest=True
        )

        # =====================================
        # Asset ratios
        # =====================================

        X["real_estate_ratio"] = (
            X["residential_assets_value"]
            / X["total_assets"].replace(0, 1)
        )

        X["bank_ratio"] = (
            X["bank_asset_value"]
            / X["total_assets"].replace(0, 1)
        )

        X["luxury_ratio"] = (
            X["luxury_assets_value"]
            / X["total_assets"].replace(0, 1)
        )

        # =====================================
        # Logs
        # =====================================

        X["log_income_annum"] = np.log1p(
            X["income_annum"]
        )

        X["log_loan_amount"] = np.log1p(
            X["loan_amount"]
        )

        X["log_total_assets"] = np.log1p(
            X["total_assets"]
        )

        # =====================================
        # Interacciones
        # =====================================

        X["income_x_cibil"] = (
            X["income_annum"]
            * X["cibil_score"]
        )

        X["loan_x_cibil"] = (
            X["loan_amount"]
            * X["cibil_score"]
        )

        return X