import os
import typing

import numpy as np

import pymia.data.conversion as conv
import pymia.data.definition as defs
import pymia.data.indexexpression as expr
import pymia.data.subjectfile as subj
from . import writer as wr


class Callback:
    """Base class for the interaction with the dataset creation.

    Implementations of the :class:`.Callback` class can be provided to :meth:`.Traverser.traverse` in order to
    write/process specific information of the original data.
    """

    def on_start(self, params: dict):
        """Called at the beginning of :meth:`.Traverser.traverse`.

        Args:
            params (dict): Parameters provided by the :class:`.Traverser`. The provided parameters will differ from
                :meth:`.Callback.on_subject`.
        """
        pass

    def on_end(self, params: dict):
        """Called at the end of :meth:`.Traverser.traverse`.

        Args:
            params (dict): Parameters provided by the :class:`.Traverser`. The provided parameters will differ from
                :meth:`.Callback.on_subject`.
        """
        pass

    def on_subject(self, params: dict):
        """Called for each subject of :meth:`.Traverser.traverse`.

        Args:
            params (dict): Parameters provided by the :class:`.Traverser` containing subject specific information
                and data.
        """
        pass


class ComposeCallback(Callback):

    def __init__(self, callbacks: typing.List[Callback]) -> None:
        """Composes many :class:`.Callback` instances and behaves like an single :class:`.Callback` instance.

        This class allows passing multiple :class:`.Callback` to :meth:`.Traverser.traverse`.

        Args:
            callbacks (list): A list of :class:`.Callback` instances.
        """
        self.callbacks = callbacks

    def on_start(self, params: dict):
        pass

    def on_end(self, params: dict):
        pass

    def on_subject(self, params: dict):
        pass


class MonitoringCallback(Callback):
    """Callback that monitors the dataset creation process by logging the progress to the console."""

    def on_start(self, params: dict):
        pass

    def on_subject(self, params: dict):
        pass

    def on_end(self, params: dict):
        pass


class WriteDataCallback(Callback):

    def __init__(self, writer: wr.Writer) -> None:
        """Callback that writes the raw data to the dataset.

        Args:
            writer (.creation.writer.Writer): The writer used to write the data.
        """
        self.writer = writer

    def on_subject(self, params: dict):
        pass


class WriteEssentialCallback(Callback):

    def __init__(self, writer: wr.Writer) -> None:
        """Callback that writes the essential information to the dataset.

        Args:
            writer (.creation.writer.Writer): The writer used to write the data.
        """
        self.writer = writer
        self.reserved_for_shape = False

    def on_start(self, params: dict):
        pass

    def on_subject(self, params: dict):
        pass


class WriteImageInformationCallback(Callback):

    def __init__(self, writer: wr.Writer, category=defs.KEY_IMAGES) -> None:
        """Callback that writes the image information (shape, origin, direction, spacing) to the dataset.

        Args:
            writer (.creation.writer.Writer): The writer used to write the data.
            category (str): The category from which to extract the information from.
        """
        self.writer = writer
        self.category = category
        self.new_subject = False

    def on_start(self, params: dict):
        pass

    def on_subject(self, params: dict):
        pass


class WriteNamesCallback(Callback):

    def __init__(self, writer: wr.Writer) -> None:
        """Callback that writes the names of the category entries to the dataset.

        Args:
            writer (.creation.writer.Writer): The writer used to write the data.
        """
        self.writer = writer

    def on_start(self, params: dict):
        pass


class WriteFilesCallback(Callback):

    def __init__(self, writer: wr.Writer) -> None:
        """Callback that writes the file names to the dataset.

        Args:
            writer (.creation.writer.Writer): The writer used to write the data.
        """
        self.writer = writer
        self.file_root = None

    @staticmethod
    def _get_common_path(subject_files):
        pass

    def on_start(self, params: dict):
        pass

    def on_subject(self, params: dict):
        pass


def get_default_callbacks(writer: wr.Writer, meta_only=False) -> ComposeCallback:
    """Provides a selection of commonly used callbacks to write the most important information to the dataset.

    Args:
        writer (.creation.writer.Writer): The writer used to write the data.
        meta_only (bool): Whether only callbacks for a metadata dataset creation should be returned.

    Returns:
        Callback: The composed selection of common callbacks.
    """
    callbacks = [MonitoringCallback(),
                 WriteDataCallback(writer),
                 WriteFilesCallback(writer),
                 WriteImageInformationCallback(writer),
                 WriteEssentialCallback(writer)]
    if not meta_only:
        callbacks.append(WriteNamesCallback(writer))
    return ComposeCallback(callbacks)
