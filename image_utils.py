import os
import urllib.request

import cv2
import numpy as np
from IPython.display import FileLink, display

try:
    from google.colab import files as colab_files
except Exception:
    colab_files = None


def download_image(url: str, output_path: str = "image.png") -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(output_path, "wb") as out_file:
        out_file.write(response.read())
    return os.path.abspath(output_path)


def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from {path}")
    return image


def save_image(image: np.ndarray, path: str) -> str:
    cv2.imwrite(path, image)
    return os.path.abspath(path)


def save_figure(fig, path: str = "final_output.png", dpi: int = 150) -> str:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return os.path.abspath(path)


def create_download_link(path: str) -> None:
    if colab_files is not None:
        colab_files.download(path)
    else:
        display(FileLink(path))
