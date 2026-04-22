import abc
import typing

import numpy as np

import pymia.data.definition as defs
import pymia.data.transformation as tfm
import pymia.data.extraction as extr


class Assembler(abc.ABC):
    """Interface for assembling images from batch, which contain parts (chunks) of the images only."""

    @abc.abstractmethod
    def add_batch(self, to_assemble, sample_indices, last_batch=False, **kwargs):
        """Add the batch results to be assembled.

        Args:
            to_assemble (object, dict): object or dictionary of objects to be assembled to an image.
            sample_indices (iterable): iterable of all the sample indices in the processed batch
            last_batch (bool): Whether the current batch is the last.
        """
        pass

    @abc.abstractmethod
    def get_assembled_subject(self, subject_index: int):
        """
        Args:
            subject_index (int): Index of the assembled subject to be retrieved.

        Returns:
            object: The assembled data of the subject (might be multiple arrays).
        """
        pass

    @property
    @abc.abstractmethod
    def subjects_ready(self):
        """list, set: The indices of the subjects that are finished assembling."""
        pass


def numpy_zeros(shape: tuple, assembling_key: str, subject_index: int):
    pass


class SubjectAssembler(Assembler):

    def __init__(self, datasource: extr.PymiaDatasource, zero_fn=numpy_zeros, assemble_interaction_fn=None):
        """Assembles predictions of one or multiple subjects.

        Assumes that the network output, i.e. to_assemble, is of shape (B, ..., C)
        where B is the batch size and C is the numbers of channels (must be at least 1) and ... refers to an arbitrary image
        dimension.

        Args:
            datasource (.PymiaDatasource): The datasource.
            zero_fn: A function that initializes the numpy array to hold the predictions.
                Args: shape: tuple with the shape of the subject's labels.
                Returns: A np.ndarray
            assemble_interaction_fn (callable, optional): A `callable` that may modify the sample and indexing before adding
                the data to the assembled array. This enables handling special cases. Must follow the
                :code:`.AssembleInteractionFn.__call__` interface. By default neither data nor indexing is modified.
        """
        self.datasource = datasource
        self.zero_fn = zero_fn
        self.assemble_interaction_fn = assemble_interaction_fn
        self._subjects_ready = set()
        self.predictions = {}

    @property
    def subjects_ready(self):
        """see :meth:`Assembler.subjects_ready`"""
        pass

    def add_batch(self, to_assemble: typing.Union[np.ndarray, typing.Dict[str, np.ndarray]], sample_indices: np.ndarray,
                  last_batch=False, **kwargs):
        pass

    def end(self):
        pass

    def add_sample(self, to_assemble, batch_idx, sample_idx):
        pass

    def _init_new_subject(self, to_assemble, subject_index):
        pass

    def get_assembled_subject(self, subject_index: int):
        """see :meth:`Assembler.get_assembled_subject`"""
        pass


def mean_merge_fn(planes: list):
    pass


class AssembleInteractionFn:
    """ Function interface enabling interaction with the `index_expression` and the `data` before it gets added to the
    assembled `prediction` in :class:`.SubjectAssembler`.


    .. automethod:: __call__
    """

    def __call__(self, key, data, index_expr, **kwargs):
        """

        Args:
            key (str): The identifier or key of the data.
            data (numpy.ndarray): The data.
            index_expr (.IndexExpression): The current index_expression that might be modified.
            **kwargs (dict): Any other arguments

        Returns:
            tuple: Modified `data` and modified `index_expression`

        """
        raise NotImplementedError()


class ApplyTransformInteractionFn(AssembleInteractionFn):

    def __init__(self, transform: tfm.Transform) -> None:
        self.transform = transform

    def __call__(self, key, data, index_expr, **kwargs):
        temp = tfm.raise_error_if_entry_not_extracted
        tfm.raise_error_entry_not_extracted = False
        ret = self.transform({key: data, defs.KEY_INDEX_EXPR: index_expr})
        tfm.raise_error_entry_not_extracted = temp

        return ret[key], ret[defs.KEY_INDEX_EXPR]


class PlaneSubjectAssembler(Assembler):

    def __init__(self, datasource: extr.PymiaDatasource, merge_fn=mean_merge_fn, zero_fn=numpy_zeros):
        """Assembles predictions of one or multiple subjects where predictions are made in all three planes.

        This class assembles the prediction from all planes (axial, coronal, sagittal) and merges the prediction
        according to :code:`merge_fn`.

        Assumes that the network output, i.e. to_assemble, is of shape (B, ..., C)
        where B is the batch size and C is the numbers of channels (must be at least 1) and ... refers to an arbitrary image
        dimension.

        Args:
            datasource (.PymiaDatasource): The datasource
            merge_fn: A function that processes a sample.
                Args: planes: list with the assembled prediction for all planes.
                Returns: Merged numpy.ndarray
            zero_fn: A function that initializes the numpy array to hold the predictions.
                Args: shape: tuple with the shape of the subject's labels, id: str identifying the subject.
                Returns: A np.ndarray
        """
        self.datasource = datasource
        self.planes = {}  # type: typing.Dict[int, SubjectAssembler]
        self._subjects_ready = set()
        self.zero_fn = zero_fn
        self.merge_fn = merge_fn

    @property
    def subjects_ready(self):
        """see :meth:`Assembler.subjects_ready`"""
        pass

    def add_batch(self, to_assemble: typing.Union[np.ndarray, typing.Dict[str, np.ndarray]], sample_indices: np.ndarray,
                  last_batch=False, **kwargs):
        """see :meth:`Assembler.add_batch`"""
        pass

    def get_assembled_subject(self, subject_index: int):
        """see :meth:`Assembler.get_assembled_subject`"""
        pass

    @staticmethod
    def _get_plane_dimension(index_expr):
        pass


class Subject2dAssembler(Assembler):

    def __init__(self, datasource: extr.PymiaDatasource) -> None:
        """Assembles predictions of two-dimensional images.

        Two-dimensional images do not specifically require assembling. For pipeline compatibility reasons this class provides
        , nevertheless, a implementation for the two-dimensional case.
        
        Args:
            datasource (.PymiaDatasource): The datasource
        """
        super().__init__()
        self.datasource = datasource
        self._subjects_ready = set()
        self.predictions = {}

    @property
    def subjects_ready(self):
        """see :meth:`Assembler.subjects_ready`"""
        pass

    def add_batch(self, to_assemble: typing.Union[np.ndarray, typing.Dict[str, np.ndarray]], sample_indices: np.ndarray,
                  last_batch=False, **kwargs):
        """see :meth:`Assembler.add_batch`"""
        pass

    def get_assembled_subject(self, subject_index):
        """see :meth:`Assembler.get_assembled_subject`"""
        pass
