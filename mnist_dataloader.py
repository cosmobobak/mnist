# this file taken from the example @ https://www.kaggle.com/code/hojjatk/read-mnist-dataset

import numpy as np
import struct
from array import array


class MnistDataloader:
    def __init__(
        self,
        training_images_filepath: str,
        training_labels_filepath: str,
        test_images_filepath: str,
        test_labels_filepath: str,
    ):
        self.train_x_path = training_images_filepath
        self.train_y_path = training_labels_filepath
        self.test_x_path = test_images_filepath
        self.test_y_path = test_labels_filepath

    def read_images_labels(
        self, x_path: str, y_path: str
    ) -> tuple[list[np.ndarray], array[int]]:
        with open(x_path, "rb") as f:
            magic, size, rows, cols = struct.unpack(">IIII", f.read(16))
            if magic != 2051:
                raise ValueError(f"Magic number mismatch, expected 2051, got {magic}")
            image_data = array("B", f.read())

        with open(y_path, "rb") as f:
            # '>II' is likely a format string representing two integers
            # (plus additional trailing data?)
            magic, size = struct.unpack(">II", f.read(8))
            if magic != 2049:
                raise ValueError(f"Magic number mismatch, expected 2049, got {magic}")
            labels = array("B", f.read())

        images: list[np.ndarray] = []
        for i in range(size):
            img = np.array(image_data[i * rows * cols : (i + 1) * rows * cols])
            img = img.reshape(28, 28)
            images.append(img)

        return images, labels

    def load_data(
        self,
    ) -> tuple[list[np.ndarray], array[int], list[np.ndarray], array[int]]:
        x_train, y_train = self.read_images_labels(self.train_x_path, self.train_y_path)
        x_test, y_test = self.read_images_labels(self.test_x_path, self.test_y_path)
        return x_train, y_train, x_test, y_test
