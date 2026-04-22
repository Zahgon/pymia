"""The continuous module provides metrics to measure image reconstruction and regression performance."""
import warnings

import numpy as np
import skimage.metrics

from .base import (NumpyArrayMetric, NotComputableMetricWarning)


class MeanAbsoluteError(NumpyArrayMetric):

    def __init__(self, metric: str = 'MAE'):
        """Represents a mean absolute error metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the mean absolute error."""
        pass


class MeanSquaredError(NumpyArrayMetric):

    def __init__(self, metric: str = 'MSE'):
        """Represents a mean squared error metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the mean squared error."""
        pass


class RootMeanSquaredError(NumpyArrayMetric):

    def __init__(self, metric: str = 'RMSE'):
        """Represents a root mean squared error metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the root mean squared error."""
        pass


class NormalizedRootMeanSquaredError(NumpyArrayMetric):

    def __init__(self, metric: str = 'NRMSE'):
        """Represents a normalized root mean squared error metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the normalized root mean squared error."""
        pass


class CoefficientOfDetermination(NumpyArrayMetric):

    def __init__(self, metric: str = 'R2'):
        """Represents a coefficient of determination (R^2) error metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the coefficient of determination (R^2) error.

        See Also:
            https://stackoverflow.com/a/45538060
        """
        pass


class PeakSignalToNoiseRatio(NumpyArrayMetric):

    def __init__(self, metric: str = 'PSNR'):
        """Represents a peak signal to noise ratio metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the peak signal to noise ratio."""
        pass


class StructuralSimilarityIndexMeasure(NumpyArrayMetric):

    def __init__(self, metric: str = 'SSIM'):
        """Represents a structural similarity index measure metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the structural similarity index measure."""
        pass
