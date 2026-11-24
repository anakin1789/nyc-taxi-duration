
# Linear Regression hyperparameter experiments

# L2 regularization strengths
REG_PARAMS = [
    0.0,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0
]

# 0.0 = Ridge (L2)
# 1.0 = Lasso (L1)
# Between 0 and 1 = Elastic Net
ELASTIC_NET_PARAM = 1.0


MAX_ITER = 50
SOLVER = "l-bfgs"
