from sklearn.svm import SVC


def create_svm_model():
    """
    Cria o modelo SVM utilizado no projeto.

    O class_weight='balanced' ajuda caso exista diferença
    na quantidade de exemplos entre as classes.
    """

    model = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced",
        random_state=42
    )

    return model


def train_model(model, X_train, y_train):
    """
    Treina o modelo SVM.
    """

    model.fit(X_train, y_train)

    return model


def predict_model(model, X_test):
    """
    Realiza a predição no conjunto de teste.
    """

    return model.predict(X_test)