from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

class KPCA_LDA:
    # kernel PCA + Linear Discriminant Analysis for multiple classification
    # StandardScaler() is for standardizing the features
    # KernelPCA() computes the nonlinear dimensionality reduction
    # LinearDiscriminantAnalysis() train the multiclass classifier
    # fit(X, y) trains the whole pipeline
    # predict(X) returns the predicted classes
    # score(X, y) calculates the accuracy
    

    def __init__(self, kernel="rbf", n_components=10, gamma=0.01, degree=3, coef0=1.0, solver="svd", eigen_solver="randomized", random_state=42):
        self.kernel = kernel
        self.n_components = n_components
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.solver = solver
        self.eigen_solver = eigen_solver
        self.random_state = random_state

        self.model = Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "kpca",
                KernelPCA(
                    n_components=self.n_components,
                    kernel=self.kernel,
                    gamma=self.gamma,
                    degree=self.degree,
                    coef0=self.coef0,
                    eigen_solver=self.eigen_solver,
                    random_state=self.random_state
                )
            ),
            (
                "lda",
                LinearDiscriminantAnalysis(
                    solver=self.solver
                )
            )
        ])

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        return self.model.score(X, y)

    def get_params(self):
        return {
            "kernel": self.kernel,
            "n_components": self.n_components,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "solver": self.solver,
            "eigen_solver": self.eigen_solver
        }

