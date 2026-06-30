import numpy as np
from skimage.feature import local_binary_pattern


def extract_lbp_features(image, radius=3, n_points=24):
    """
    Extrai um histograma LBP da imagem.
    """

    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    lbp = local_binary_pattern(
        image,
        P=n_points,
        R=radius,
        method="uniform"
    )

    n_bins = n_points + 2

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )

    hist = hist.astype("float32")
    hist = hist / (hist.sum() + 1e-7)

    return hist