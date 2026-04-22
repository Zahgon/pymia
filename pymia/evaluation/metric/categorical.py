"""The categorical module provides metrics to measure image segmentation performance."""
import abc
import math
import warnings

import numpy as np
import SimpleITK as sitk

from .base import (ConfusionMatrixMetric, DistanceMetric, SpacingMetric, NumpyArrayMetric,
                   NotComputableMetricWarning)


class AreaMetric(SpacingMetric, abc.ABC):

    def __init__(self, metric: str = 'AREA'):
        """Represents an area metric base class.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def _calculate_area(self, image: np.ndarray, slice_number: int = -1) -> float:
        """Calculates the area of a slice in a binary image.

        Args:
            image (np.ndarray): The binary 2-D or 3-D image. 3-D images must be of shape (Z, Y, X), meaning image slices as the
                first dimension.
            slice_number (int): The slice number to calculate the area.
                Defaults to -1, which will calculate the area on the intermediate slice.
        """
        pass


class VolumeMetric(SpacingMetric, abc.ABC):

    def __init__(self, metric: str = 'VOL'):
        """Represents a volume metric base class.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def _calculate_volume(self, image: np.ndarray) -> float:
        """Calculates the volume of a label image.

        Args:
            image (np.ndarray): The binary 3-D label image.
        """
        pass


class Accuracy(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'ACURCY'):
        """Represents an accuracy metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the accuracy."""
        pass


class AdjustedRandIndex(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'ADJRIND'):
        """Represents an adjusted rand index metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the adjusted rand index."""
        pass


class AreaUnderCurve(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'AUC'):
        """Represents an area under the curve metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the area under the curve."""
        pass


class AverageDistance(SpacingMetric):

    def __init__(self, metric: str = 'AVGDIST'):
        """Represents an average (Hausdorff) distance metric.

        Calculates the distance between the set of non-zero pixels of two images using the following equation:

        .. math:: AVD(A,B) = max(d(A,B), d(B,A)),

        where

        .. math:: d(A,B) = \\frac{1}{N} \\sum_{a \\in A} \\min_{b \\in B} \\lVert a - b \\rVert

        is the directed Hausdorff distance and :math:`A` and :math:`B` are the set of non-zero pixels in the images.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the average (Hausdorff) distance."""
        pass


class CohenKappaCoefficient(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'KAPPA'):
        """Represents a Cohen's kappa coefficient metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the Cohen's kappa coefficient."""
        pass


class DiceCoefficient(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'DICE'):
        """Represents a Dice coefficient metric with empty target handling, defined as:

        .. math:: \\begin{cases} 1 & \\left\\vert{y}\\right\\vert = \\left\\vert{\\hat y}\\right\\vert = 0 \\\\ Dice(y,\\hat y) & \\left\\vert{y}\\right\\vert > 0 \\\\ \\end{cases}

        where :math:`\\hat y` is the prediction and :math:`y` the target.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the Dice coefficient."""
        pass


class FalseNegative(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'FN'):
        """Represents a false negative metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the false negatives."""
        pass


class FalsePositive(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'FP'):
        """Represents a false positive metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the false positives."""
        pass


class Fallout(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'FALLOUT'):
        """Represents a fallout (false positive rate) metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the fallout (false positive rate)."""
        pass


class FalseNegativeRate(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'FNR'):
        """Represents a false negative rate metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the false negative rate."""
        pass


class FMeasure(ConfusionMatrixMetric):

    def __init__(self, beta: float = 1.0, metric: str = 'FMEASR'):
        """Represents a F-measure metric.

        Args:
            beta (float): The beta to trade-off precision and recall.
                Use 0.5 or 2 to calculate the F0.5 and F2 measure, respectively.
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)
        self.beta = beta

    def calculate(self):
        """Calculates the F1 measure."""
        pass


class GlobalConsistencyError(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'GCOERR'):
        """Represents a global consistency error metric.

        Implementation based on Martin 2001. todo(fabianbalsiger): add entire reference

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the global consistency error."""
        pass


class HausdorffDistance(DistanceMetric):

    def __init__(self, percentile: float = 100.0, metric: str = 'HDRFDST'):
        """Represents a Hausdorff distance metric.

        Calculates the distance between the set of non-zero pixels of two images using the following equation:

        .. math:: H(A,B) = max(h(A,B), h(B,A)),

        where

        .. math:: h(A,B) = \\max_{a \\in A} \\min_{b \\in B} \\lVert a - b \\rVert

        is the directed Hausdorff distance and :math:`A` and :math:`B` are the set of non-zero pixels in the images.

        Args:
            percentile (float): The percentile (0, 100] to compute, i.e. 100 computes the Hausdorff distance and
                95 computes the 95th Hausdorff distance.
            metric (str): The identification string of the metric.

        See Also:
            - Nikolov, S., Blackwell, S., Mendes, R., De Fauw, J., Meyer, C., Hughes, C., … Ronneberger, O. (2018). Deep learning to achieve clinically applicable segmentation of head and neck anatomy for radiotherapy. http://arxiv.org/abs/1809.04430
            - `Original implementation <https://github.com/deepmind/surface-distance>`_
        """
        super().__init__(metric)
        self.percentile = percentile

    def calculate(self):
        """Calculates the Hausdorff distance."""
        pass


class InterclassCorrelation(NumpyArrayMetric):

    def __init__(self, metric: str = 'ICCORR'):
        """Represents an interclass correlation metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the interclass correlation."""
        pass


class JaccardCoefficient(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'JACRD'):
        """Represents a Jaccard coefficient metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the Jaccard coefficient."""
        pass


class MahalanobisDistance(NumpyArrayMetric):

    def __init__(self, metric: str = 'MAHLNBS'):
        """Represents a Mahalanobis distance metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the Mahalanobis distance."""
        pass


class MutualInformation(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'MUTINF'):
        """Represents a mutual information metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the mutual information."""
        pass


class Precision(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'PRCISON'):
        """Represents a precision metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the precision."""
        pass


class PredictionArea(AreaMetric):

    def __init__(self, slice_number: int = -1, metric: str = 'PREDAREA'):
        """Represents a prediction area metric.

        Args:
            slice_number (int): The slice number to calculate the area.
                Defaults to -1, which will calculate the area on the intermediate slice.
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)
        self.slice_number = slice_number

    def calculate(self):
        """Calculates the predicted area on a specified slice in mm2."""
        pass


class PredictionVolume(VolumeMetric):

    def __init__(self, metric: str = 'PREDVOL'):
        """Represents a prediction volume metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the predicted volume in mm3."""
        pass


class ProbabilisticDistance(NumpyArrayMetric):

    def __init__(self, metric: str = 'PROBDST'):
        """Represents a probabilistic distance metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the probabilistic distance."""
        pass


class RandIndex(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'RNDIND'):
        """Represents a rand index metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the rand index."""
        pass


class ReferenceArea(AreaMetric):

    def __init__(self, slice_number: int = -1, metric: str = 'REFAREA'):
        """Represents a reference area metric.

        Args:
            slice_number (int): The slice number to calculate the area.
                Defaults to -1, which will calculate the area on the intermediate slice.
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)
        self.slice_number = slice_number

    def calculate(self):
        """Calculates the reference area on a specified slice in mm2."""
        pass


class ReferenceVolume(VolumeMetric):

    def __init__(self, metric: str = 'REFVOL'):
        """Represents a reference volume metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the reference volume in mm3."""
        pass


class Sensitivity(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'SNSVTY'):
        """Represents a sensitivity (true positive rate or recall) metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the sensitivity (true positive rate)."""
        pass


class Specificity(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'SPCFTY'):
        """Represents a specificity metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the specificity."""
        pass


class SurfaceDiceOverlap(DistanceMetric):

    def __init__(self, tolerance: float = 1, metric: str = 'SURFDICE'):
        """Represents a surface Dice coefficient overlap metric.

        Args:
            tolerance (float): The tolerance of the surface distance in mm.
            metric (str): The identification string of the metric.

        See Also:
            - Nikolov, S., Blackwell, S., Mendes, R., De Fauw, J., Meyer, C., Hughes, C., … Ronneberger, O. (2018). Deep learning to achieve clinically applicable segmentation of head and neck anatomy for radiotherapy. http://arxiv.org/abs/1809.04430
            - `Original implementation <https://github.com/deepmind/surface-distance>`_
        """
        super().__init__(metric)
        self.tolerance = tolerance

    def calculate(self):
        """Calculates the surface Dice coefficient overlap."""
        pass


class SurfaceOverlap(DistanceMetric):

    def __init__(self, tolerance: float = 1.0, prediction_to_reference: bool = True, metric: str = 'SURFOVLP'):
        """Represents a surface overlap metric.

        Computes the overlap of the reference surface with the predicted surface and vice versa allowing a
        specified tolerance (maximum surface-to-surface distance that is regarded as overlapping).
        The overlapping fraction is computed by correctly taking the area of each surface element into account.

        Args:
            tolerance (float): The tolerance of the surface distance in mm.
            prediction_to_reference (bool): Computes the prediction to reference if `True`, otherwise the reference to prediction.
            metric (str): The identification string of the metric.

        See Also:
            - Nikolov, S., Blackwell, S., Mendes, R., De Fauw, J., Meyer, C., Hughes, C., … Ronneberger, O. (2018). Deep learning to achieve clinically applicable segmentation of head and neck anatomy for radiotherapy. http://arxiv.org/abs/1809.04430
            - `Original implementation <https://github.com/deepmind/surface-distance>`_
        """
        super().__init__(metric)
        self.tolerance = tolerance
        self.prediction_to_reference = prediction_to_reference

    def calculate(self):
        """Calculates the surface overlap."""
        pass


class TrueNegative(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'TN'):
        """Represents a true negative metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the true negatives."""
        pass


class TruePositive(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'TP'):
        """Represents a true positive metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the true positives."""
        pass


class VariationOfInformation(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'VARINFO'):
        """Represents a variation of information metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the variation of information."""
        pass


class VolumeSimilarity(ConfusionMatrixMetric):

    def __init__(self, metric: str = 'VOLSMTY'):
        """Represents a volume similarity metric.

        Args:
            metric (str): The identification string of the metric.
        """
        super().__init__(metric)

    def calculate(self):
        """Calculates the volume similarity."""
        pass
