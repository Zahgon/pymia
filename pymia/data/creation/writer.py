import abc
import os

import numpy as np
import h5py

import pymia.data.indexexpression as expr


class Writer(abc.ABC):
    """Represents the abstract dataset writer defining an interface for the writing process."""

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    @abc.abstractmethod
    def close(self):
        """Close the writer."""
        pass

    @abc.abstractmethod
    def open(self):
        """Open the writer."""
        pass

    @abc.abstractmethod
    def reserve(self, entry: str, shape: tuple, dtype=None):
        """Reserve space in the dataset for later writing.

        Args:
            entry(str): The dataset entry to be created.
            shape(tuple): The shape to be reserved.
            dtype: The dtype.
        """
        pass

    @abc.abstractmethod
    def fill(self, entry: str, data, index: expr.IndexExpression = None):
        """Fill parts of a reserved dataset entry.

        Args:
            entry(str): The dataset entry to be filled.
            data(object): The data to write.
            index(.IndexExpression): The slicing expression.
        """
        pass

    @abc.abstractmethod
    def write(self, entry: str, data, dtype=None):
        """Create and write entry.

        Args:
            entry(str): The dataset entry to be written.
            data(object): The data to write.
            dtype: The dtype.
        """
        pass


class Hdf5Writer(Writer):
    str_type = h5py.special_dtype(vlen=str)

    def __init__(self, file_path: str) -> None:
        """Writer class for HDF5 file type.

        Args:
            file_path(str): The path to the dataset file to write.
        """
        self.h5 = None  # type: h5py.File
        self.file_path = file_path

    def close(self):
        """see :meth:`.Writer.close`"""
        pass

    def open(self):
        """see :meth:`.Writer.open`"""
        pass

    def reserve(self, entry: str, shape: tuple, dtype=None):
        """see :meth:`.Writer.reserve`"""
        pass

    def fill(self, entry: str, data, index: expr.IndexExpression = None):
        """see :meth:`.Writer.fill`"""
        pass

    def write(self, entry: str, data, dtype=None):
        """see :meth:`.Writer.write`"""
        pass


def get_writer(file_path: str) -> Writer:
    """Get the dataset writer corresponding to the file extension.

        Args:
            file_path(str): The path of the dataset file to be written.

        Returns:
            .creation.writer.Writer: Writer corresponding to dataset file extension.
        """
    extension = os.path.splitext(file_path)[1]
    if extension not in writer_registry:
        raise ValueError('unknown dataset file extension "{}"'.format(extension))

    return writer_registry[extension](file_path)


writer_registry = {'.h5': Hdf5Writer, '.hdf5': Hdf5Writer}
"""Registry defining the mapping between file extension and :class:`.Writer` class. 
    Alternative writers need to be added to this registry in order to use :func:`.get_writer`."""
