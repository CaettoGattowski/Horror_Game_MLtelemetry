from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, ClassifierMixin

class KPCA_SVM(BaseEstimator, ClassifierMixin):
    # kernel PCA + SVM for multiple classification
    # StandardScaler() is for standardizing the features
    # KernelPCA() computes the nonlinear dimensionality reduction
    # SVM trains the multiclass classifier
    # fit(X, y) trains the whole pipeline
    # predict(X) returns the predicted classes
    # score(X, y) calculates the accuracy
    

    def __init__(self, kernel="rbf", n_components=10, gamma=0.01, degree=3, coef0=1.0, eigen_solver="randomized",
                 random_state=42, svm_kernel="rbf", svm_C=1.0, svm_gamma="scale", svm_degree=3, svm_coef0=0.0):
        self.kernel = kernel
        self.n_components = n_components
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.eigen_solver = eigen_solver
        self.random_state = random_state
        self.svm_kernel = svm_kernel
        self.svm_C = svm_C
        self.svm_gamma = svm_gamma
        self.svm_degree = svm_degree
        self.svm_coef0 = svm_coef0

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
                "svc",
                SVC(
                    kernel=self.svm_kernel,
                    C=self.svm_C,
                    gamma=self.svm_gamma,
                    degree=self.svm_degree,
                    coef0=self.svm_coef0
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