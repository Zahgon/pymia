"""The writer module provides classes to write evaluation results.

All writers inherit the :class:`pymia.evaluation.writer.Writer`, which writes the results when
calling :meth:`pymia.evaluation.writer.Writer.write`. Currently, pymia has CSV file
(:class:`pymia.evaluation.writer.CSVWriter` and :class:`pymia.evaluation.writer.CSVStatisticsWriter`) and
console writers (:class:`pymia.evaluation.writer.ConsoleWriter` and :class:`pymia.evaluation.writer.ConsoleStatisticsWriter`).
"""
import abc
import csv
import logging
import os
import typing

import numpy as np

import pymia.evaluation.evaluator as evaluator


class Writer(abc.ABC):
    """Represents an evaluation results writer base class."""

    @abc.abstractmethod
    def write(self, results: typing.List[evaluator.Result], **kwargs):
        """Writes the evaluation results.

        Args:
            results (list of evaluator.Result): The evaluation results.
        """
        raise NotImplementedError


class ConsoleWriterHelper:

    def __init__(self, use_logging: bool = False):
        """Represents a console writer helper.

        Args:
            use_logging (bool): Indicates whether to use the Python logging module or not.
        """
        self.use_logging = use_logging

    def format_and_write(self, lines: list):
        """Formats and writes the results.

        Args:
            lines (list of lists): The lines to write. Each line is a list of columns.
        """
        pass


class StatisticsAggregator:

    def __init__(self, functions: dict = None):
        """Represents a statistics evaluation results aggregator.

        Args:
            functions (dict): The numpy function handles to calculate the statistics.
        """
        super().__init__()

        if functions is None:
            functions = {'MEAN': np.mean, 'STD': np.std}
        self.functions = functions

    def calculate(self, results: typing.List[evaluator.Result]) -> typing.List[evaluator.Result]:
        """Calculates aggregated results (e.g., mean and standard deviation of a metric over all cases).

        Args:
            results (typing.List[evaluator.Result]): The results to aggregate.

        Returns:
            typing.List[evaluator.Result]: The aggregated results.
        """
        pass


class CSVWriter(Writer):

    def __init__(self, path: str, delimiter: str = ';'):
        """Represents a CSV file evaluation results writer.

        Args:
            path (str): The CSV file path.
            delimiter (str): The CSV column delimiter.
        """
        super().__init__()
        self.path = path
        self.delimiter = delimiter

        # check file extension
        if not self.path.lower().endswith('.csv'):
            self.path = os.path.join(self.path, '.csv')

    def write(self, results: typing.List[evaluator.Result], **kwargs):
        """Writes the evaluation results to a CSV file.

        Args:
            results (typing.List[evaluator.Result]): The evaluation results.
        """
        pass


class ConsoleWriter(Writer):

    def __init__(self, precision: int = 3, use_logging: bool = False):
        """Represents a console evaluation results writer.

        Args:
            precision (int): The decimal precision.
            use_logging (bool): Indicates whether to use the Python logging module or not.
        """
        super().__init__()

        self.write_helper = ConsoleWriterHelper(use_logging)
        self.precision = precision

    def write(self, results: typing.List[evaluator.Result], **kwargs):
        """Writes the evaluation results.

        Args:
            results (typing.List[evaluator.Result]): The evaluation results.
        """
        pass


class CSVStatisticsWriter(Writer):

    def __init__(self, path: str, delimiter: str = ';', functions: dict = None):
        """Represents a CSV file evaluation results statistics writer.

        Args:
            path (str): The CSV file path.
            delimiter (str): The CSV column delimiter.
            functions (dict): The functions to calculate the statistics.
        """
        super().__init__()
        self.aggregator = StatisticsAggregator(functions)
        self.path = path
        self.delimiter = delimiter

        # check file extension
        if not self.path.lower().endswith('.csv'):
            self.path = os.path.join(self.path, '.csv')

    def write(self, results: typing.List[evaluator.Result], **kwargs):
        """Writes the evaluation statistic results (e.g., mean and standard deviation of a metric over all cases).

        Args:
            results (typing.List[evaluator.Result]): The evaluation results.
        """
        pass


class ConsoleStatisticsWriter(Writer):

    def __init__(self, precision: int = 3, use_logging: bool = False,
                 functions: dict = None):
        """Represents a console evaluation results statistics writer.

        Args:
            precision (int): The float precision.
            use_logging (bool): Indicates whether to use the Python logging module or not.
            functions (dict): The function handles to calculate the statistics.
        """
        super().__init__()
        self.aggregator = StatisticsAggregator(functions)
        self.write_helper = ConsoleWriterHelper(use_logging)
        self.precision = precision

    def write(self, results: typing.List[evaluator.Result], **kwargs):
        """Writes the evaluation statistic results (e.g., mean and standard deviation of a metric over all cases).

        Args:
            results (typing.List[evaluator.Result]): The evaluation results.
        """
        pass
