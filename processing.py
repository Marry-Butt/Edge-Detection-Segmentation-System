import cv2
import numpy as np


def simple_threshold(gray, thresh_value: int, max_value: int = 255) -> np.ndarray:
    _, thresh = cv2.threshold(gray, thresh_value, max_value, cv2.THRESH_BINARY)
    return thresh


def adaptive_threshold(gray, max_value: int = 255, block_size: int = 11, c: int = 2) -> np.ndarray:
    if block_size % 2 == 0:
        block_size += 1
    block_size = max(3, min(block_size, 51))
    return cv2.adaptiveThreshold(
        gray,
        max_value,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def morphology(binary_image: np.ndarray, operation: str, kernel_size: int = 3) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = max(1, kernel_size)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    if operation == "Erode":
        return cv2.erode(binary_image, kernel, iterations=1)
    if operation == "Dilate":
        return cv2.dilate(binary_image, kernel, iterations=1)
    return binary_image


def sobel_edge_detection(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    sobel = np.uint8(np.clip(cv2.magnitude(sx, sy), 0, 255))
    return sobel


def canny_edge_detection(gray: np.ndarray, threshold1: int, threshold2: int) -> np.ndarray:
    return cv2.Canny(gray, threshold1, threshold2)
