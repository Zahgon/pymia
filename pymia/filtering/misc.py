"""The misc (miscellaneous) module provides filters, which don't have a classical purpose."""
import os
import subprocess
import tempfile
import typing

import numpy as np
import SimpleITK as sitk

import pymia.filtering.filter as pymia_fltr


class Relabel(pymia_fltr.Filter):

    def __init__(self, label_changes: typing.Dict[int, typing.Union[int, tuple]]) -> None:
        """Represents a relabel filter.

        Args:
            label_changes(typing.Dict[int, typing.Union[int, tuple]]): Label change rule where the key is the new label
                and the value the existing (can be multiple) label.
        """
        super().__init__()
        self.label_changes = label_changes

    def execute(self, image: sitk.Image, params: pymia_fltr.FilterParams = None) -> sitk.Image:
        """Executes the relabeling of the label image.

        Args:
            image (sitk.Image): The image to filter.
            params (FilterParams): The filter parameters (unused).

        Returns:
            sitk.Image: The filtered image.
        """
        pass

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        str_list = []
        for k, v in self.label_changes.items():
            str_list.append('{}->{}'.format(k, v))
        return 'Relabel:\n' \
               ' label_changes: {label_changes}\n' \
            .format(self=self, label_changes='; '.join(str_list))


class SizeCorrectionParams(pymia_fltr.FilterParams):

    def __init__(self, reference_shape: tuple) -> None:
        """Represents size (shape) correction filter parameters used by the :class:`.SizeCorrection` filter.

        Args:
            reference_shape (tuple): The reference or target shape.
        """
        self.dims = len(reference_shape)
        self.reference_shape = reference_shape


class SizeCorrection(pymia_fltr.Filter):

    def __init__(self, two_sided: bool = True, pad_constant: float = 0.0) -> None:
        """Represents a filter to correct the shape/size by padding or cropping.

        Args:
            two_sided (bool): Indicates whether the cropping and padding should be applied on one or both side(s) of the dimension.
            pad_constant (float): The constant value used for padding.
        """
        super().__init__()
        self.two_sided = two_sided
        self.pad_constant = pad_constant

    def execute(self, image: sitk.Image, params: SizeCorrectionParams = None) -> sitk.Image:
        """Executes the shape/size correction by padding or cropping.

        Args:
            image (sitk.Image): The image to filter.
            params (SizeCorrectionParams): The filter parameters containing the reference (target) shape.

        Returns:
            sitk.Image: The filtered image.
        """
        pass

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'SizeCorrectionFilter:\n' \
               ' two_sided: {self.two_sided}\n' \
            .format(self=self)


class CmdlineExecutorParams(pymia_fltr.FilterParams):

    def __init__(self, arguments: typing.List[str]) -> None:
        """Command line executor filter parameters used by the :class:`.CmdlineExecutor` filter.

        Args:
            arguments (typing.List[str]): Additional arguments for the command line execution.
        """
        self.arguments = arguments


class CmdlineExecutor(pymia_fltr.Filter):

    def __init__(self, executable_path: str):
        """Represents a command line executable.

        Use this filter to execute for instance a C++ command line program, which loads and image, processes, and saves it.

        Args:
            executable_path (str): The path to the executable to run.
        """
        super().__init__()
        self.executable_path = executable_path

    def execute(self, image: sitk.Image, params: CmdlineExecutorParams = None) -> sitk.Image:
        """Executes a command line program.

        Args:
            image (sitk.Image): The image to filter.
            params (CmdlineExecutorParams): The execution specific command line parameters.

        Returns:
            sitk.Image: The filtered image.
        """
        pass

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'CmdlineExecutor:\n' \
               ' executable_path: {self.executable_path}\n' \
            .format(self=self)
