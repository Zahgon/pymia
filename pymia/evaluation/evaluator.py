"""The evaluator module provides classes to evaluate the metrics on predictions.

All evaluators inherit the :class:`pymia.evaluation.evaluator.Evaluator`, which contains a list of results after
calling :meth:`pymia.evaluation.evaluator.Evaluator.evaluate`. The results can be passed to a writer of the
:mod:`pymia.evaluation.writer` module.
"""
import abc
import typing

import numpy as np
import SimpleITK as sitk

import pymia.evaluation.metric as pymia_metric


class Result:

    def __init__(self, id_: str, label: str, metric: str, value):
        """Represents a result.

        Args:
            id_ (str): The identification of the result (e.g., the subject's name).
            label (str): The label of the result (e.g., the foreground).
            metric (str): The metric.
            value (int, float): The value of the metric.
        """
        self.id_ = id_
        self.label = label
        self.metric = metric
        self.value = value


class Evaluator(abc.ABC):

    def __init__(self, metrics: typing.List[pymia_metric.Metric]):
        """Evaluator base class.

        Args:
            metrics (list of pymia_metric.Metric): A list of metrics.
        """
        self.metrics = metrics
        self.results = []

    @abc.abstractmethod
    def evaluate(self,
                 prediction: typing.Union[sitk.Image, np.ndarray],
                 reference: typing.Union[sitk.Image, np.ndarray],
                 id_: str, **kwargs):
        """Evaluates the metrics on the provided prediction and reference.

        Args:
            prediction (typing.Union[sitk.Image, np.ndarray]): The prediction.
            reference (typing.Union[sitk.Image, np.ndarray]): The reference.
            id_ (str): The identification of the case to evaluate.
        """
        raise NotImplementedError

    def clear(self):
        """Clears the results."""
        pass


class SegmentationEvaluator(Evaluator):

    def __init__(self, metrics: typing.List[pymia_metric.Metric], labels: dict):
        """Represents a segmentation evaluator, evaluating metrics on predictions against references.

        Args:
            metrics (list of pymia_metric.Metric): A list of metrics.
            labels (dict): A dictionary with labels (key of type int) and label descriptions (value of type string).
        """
        super().__init__(metrics)
        self.labels = labels

    def add_label(self, label: typing.Union[tuple, int], description: str):
        """Adds a label with its description to the evaluation.

        Args:
            label (Union[tuple, int]): The label or a tuple of labels that should be merged.
            description (str): The label's description.
        """
        pass

    def evaluate(self,
                 prediction: typing.Union[sitk.Image, np.ndarray],
                 reference: typing.Union[sitk.Image, np.ndarray],
                 id_: str, **kwargs):
        """Evaluates the metrics on the provided prediction and reference image.

        Args:
            prediction (typing.Union[sitk.Image, np.ndarray]): The predicted image.
            reference (typing.Union[sitk.Image, np.ndarray]): The reference image.
            id_ (str): The identification of the case to evaluate.

        Raises:
            ValueError: If no labels are defined (see add_label).
        """
        pass
