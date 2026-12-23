from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_log_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor


LAGS = [f"score_lag_{lag}" for lag in range(4)]


def estimators():
    forest = dict(n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=2)
    return {
        "Mean": DummyRegressor(strategy="mean"),
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.001)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=1, epsilon=0.1)),
        "Random Forest": RandomForestRegressor(**forest),
        "Extra Trees": ExtraTreesRegressor(**forest),
        "HistGBoost": HistGradientBoostingRegressor(loss="absolute_error", max_iter=80,
            max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=80, max_depth=4, learning_rate=0.1,
            tree_method="hist", random_state=42, n_jobs=2),
        "LightGBM": LGBMRegressor(n_estimators=80, num_leaves=15, random_state=42,
            n_jobs=2, verbosity=-1),
        "CatBoost": CatBoostRegressor(iterations=80, depth=4, learning_rate=0.1,
            random_seed=42, thread_count=2, verbose=False, allow_writing_files=False),
    }


