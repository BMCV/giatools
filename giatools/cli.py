import argparse
import json
import types

import numpy as _np

from . import (
    image as _image,
    image_processor as _image_processor,
    typing as _T,
)


def _broadcast_inputs(
    destination_shape: _T.Tuple[int, ...],
    input_images: _T.List[_image.Image],
) -> _T.List[_image.Image]:
    result = []
    for image in input_images:
        if image.shape != destination_shape:
            try:
                data = _np.broadcast_to(image.data, destination_shape)
            except ValueError as exc:
                raise ValueError('Input image cannot be broadcast to the non-broadcast shape.') from exc
            image = _image.Image(
                data,
                axes=image.axes,
                metadata=image.metadata,
                original_axes=image.original_axes,
            )
        result.append(image)
    return result


class ToolBaseplate:
    """
    Baseplate for command-line tools in Galaxy Image Analysis.

    Example:

        The following example implements a simple thresholding tool that reads an input image from a file path and
        performs thresholding based on the mean pixel value. Only the YX axes are processed jointly. This means that,
        for multi-channel images, the thresholding is applied independently to each channel. For 3-D images, the
        thresholding is also applied independently to each z-slice, and for multi-frame images (time series), it is
        applied independently to each frame. The output is written as a binary image (uint8 with 0/255 labels).

        .. literalinclude :: examples/cli.py

        This code forges a command-line tool that can cope with different input image formats (including TIFF and
        Zarr), a variety of different image axes in arbitrary orders, and preserves important image metadata that can
        be crucial for subsequent analysis steps. The tool can be executed from the command line as follows:

        .. command-output:: python -m examples.cli --help

        The `--params` argument is optional in this example, but could be used to provide the path to a JSON file that
        is generated as `configfile`_ from the Galaxy tool wrapper.

        .. _configfile: https://docs.galaxyproject.org/en/latest/dev/schema.html#tool-configfiles-configfile

        .. command-output:: python -m examples.cli --verbose --input data/input4_uint8.png --output /tmp/output.png
    """

    args: _T.Optional[types.SimpleNamespace] = None
    """
    Command-line arguments parsed from the command line (including the loaded input images, that are provided via the
    `args.input_images` dictionary). The unparsed command-line arguments (e.g., image file paths) are accessible via
    the `args.raw_args` namespace.
    """

    input_keys: _T.List[str]
    """
    List of input image keys.
    """

    output_keys: _T.List[str]
    """
    List of output image keys.
    """

    processor: _T.Optional[_image_processor.ImageProcessor] = None
    """
    The :py:class:`giatools.image_processor.ImageProcessor` instantiated latest via the :py:meth:`create_processor`
    method.
    """

    def __init__(self, *args, params_required=True, **kwargs):
        self.parser = argparse.ArgumentParser(*args, **kwargs)
        self.parser.add_argument('--params', type=str, required=params_required)
        self.parser.add_argument('--verbose', action='store_true', default=False)
        self.input_keys = list()
        self.output_keys = list()
        self._broadcast_keys = set()

    def _require_unused_key(self, key: str):
        if key in self.input_keys or key in self.output_keys:
            raise ValueError(f'Key "{key}" already exists.')

    def add_input_image(self, key: str, required: bool = True, broadcast: bool = False):
        """
        Add a named input image argument to the parser.

        If `broadcast` is true, the image does not determine the output shape and its singleton dimensions are
        broadcast to the shape of the non-broadcast inputs. Input files are normalized to the same axes when read, so
        their original axes may differ (e.g., YX and YXC). Non-broadcast inputs must have the same normalized shape.
        At least one input image must be non-broadcast. The first such input supplies the output axes and metadata.
        Broadcasting does not modify the image in `args.input_images`.

        Example::

            tool.add_input_image('mask', broadcast=True)
            tool.add_input_image('image')
            tool.add_output_image('output')
            for section in tool.run('YX'):
                section['output'] = section['image'].data * (
                    section['mask'].data != 0
                )

        Raises:
            ValueError: If the key is already used.
        """
        self._require_unused_key(key)
        self.input_keys.append(key)
        if broadcast:
            self._broadcast_keys.add(key)
        self.parser.add_argument(f'--{key}', type=str, required=required)

    def add_output_image(self, key: str, required: bool = True):
        """
        Add an argument for a path for an output image to the parser.

        Raises:
            ValueError: If the key is already used.
        """
        self._require_unused_key(key)
        self.output_keys.append(key)
        self.parser.add_argument(f'--{key}', type=str, required=required)

    def _read_image(self, args: types.SimpleNamespace, key: str, filepath: str) -> _image.Image:
        image = _image.Image.read(filepath)
        if args.verbose:
            image_metadata_str = str(image.metadata)
            print(f'[{key}] Input image axes: {image.original_axes}')
            print(f'[{key}] Input image shape: {image.original_shape}')
            print(f'[{key}] Input image dtype: {image.data.dtype}')
            if image_metadata_str:
                print(f'[{key}] Input image {image_metadata_str}')
        return image

    def parse_args(self) -> types.SimpleNamespace:
        """
        Parse the command-line arguments and return a namespace that contains the JSON-encoded parameters, the input
        images, and the output image file paths. The :py:attr:`args` attribute is also populated.
        """
        args = self.parser.parse_args()
        input_filepaths = {key: getattr(args, key) for key in self.input_keys}
        input_images = {
            key: self._read_image(args, key, filepath)
            for key, filepath in input_filepaths.items()
            if filepath is not None
        }
        output_filepaths = {key: getattr(args, key) for key in self.output_keys}
        if args.params is None:
            params = None
        else:
            with open(args.params, 'r') as fp_params:
                params = json.load(fp_params)
        self.args = types.SimpleNamespace(
            params=params,
            verbose=args.verbose,
            input_filepaths=input_filepaths,
            input_images=input_images,
            output_filepaths=output_filepaths,
            raw_args=args,
        )
        return self.args

    def run(
        self,
        joint_axes: str,
        write_output_images: bool = True,
        **kwargs: str,
    ) -> _T.Iterator[_image_processor.ProcessorIteration]:
        """
        Use the :py:meth:`create_processor` method to spin up a :py:class:`giatools.image_processor.ImageProcessor`
        with the input images parsed from the command line, and write the output images to the file paths specified via
        command line arguments (if `write_output_images` is `True`).

        .. note::

            This method requires **Python 3.11** or later.

        Raises:
            RuntimeError: If Python version is less than 3.11.
        """
        output_dtype_hints = {
            kwarg.split('_dtype_hint')[0]: kwargs[kwarg]
            for kwarg in kwargs if kwarg.endswith('_dtype_hint')
        }
        yield from self.create_processor().process(joint_axes=joint_axes, output_dtype_hints=output_dtype_hints)
        if write_output_images:
            self.write_output_images()

    @property
    def output_shape(self) -> _T.Tuple[int, ...]:
        """
        The shape of the first provided input image registered with `broadcast=False`. All other provided
        non-broadcast inputs must have the same shape and axes; inputs registered with `broadcast=True` do not
        influence the shape. The command-line arguments are parsed if :py:attr:`args` is not already populated.

        Raises:
            ValueError: If no non-broadcast input is provided, or non-broadcast inputs have different shapes or axes.
        """
        args = self.args or self.parse_args()
        images = [image for key, image in args.input_images.items() if key not in self._broadcast_keys]
        if not images:
            raise ValueError('Output shape is undetermined: At least one non-broadcast input image must be provided.')
        shape = images[0].shape
        if any(image.shape != shape or image.axes != images[0].axes for image in images[1:]):
            raise ValueError(
                'Output shape is undetermined: All non-broadcast input images must have the same shape and axes.'
            )
        return shape

    def create_processor(self) -> _image_processor.ImageProcessor:
        """
        Create a :py:class:`giatools.image_processor.ImageProcessor` with the input images parsed from the command
        line. The :py:class:`giatools.image_processor.ImageProcessor` is returned and also made available via the
        :py:attr:`processor` attribute.

        The command line arguments are obtained via the :py:meth:`parse_args` method unless the :py:attr:`args`
        attribute is already populated (which has precedence).

        Inputs registered with `broadcast=True` are broadcast to the non-broadcast input shape. Broadcast NumPy views
        are read-only. Manually supplied input images must already have the same axes.

        Raises:
            ValueError: If no non-broadcast input is provided, or inputs have incompatible shapes or axes.
        """
        args = self.args or self.parse_args()
        assert self.args is not None  # sanity check
        destination_shape = self.output_shape
        non_broadcast = {key: image for key, image in args.input_images.items() if key not in self._broadcast_keys}
        broadcast = {key: image for key, image in args.input_images.items() if key in self._broadcast_keys}
        input_images = dict(non_broadcast)
        input_images.update(zip(broadcast, _broadcast_inputs(destination_shape, list(broadcast.values()))))
        self.processor = _image_processor.ImageProcessor(**input_images)
        return self.processor

    def write_output_images(self):
        """
        Write the output images to the file paths specified via command line arguments.

        The output images are obtained from the :py:class:`giatools.image_processor.ImageProcessor` referenced by the
        :py:attr:`processor` attribute. The command line arguments must be provided via the :py:attr:`args` attribute.

        Raises:
            RuntimeError: If the pre-conditions are not met (:py:attr:`args` or :py:attr:`processor` attributes are not
                populated).
        """
        if self.args is None:
            raise RuntimeError('Command-line arguments have not been parsed; cannot write outputs.')
        if self.processor is None:
            raise RuntimeError('Image processor has not been created; cannot write outputs.')
        for key, filepath in self.args.output_filepaths.items():
            output_image = self.processor.outputs[key].normalize_axes_like(self.processor.image0.original_axes)
            if self.args.verbose:
                output_metadata_str = str(output_image.metadata)
                print(f'[{key}] Output image axes: {output_image.axes}')
                print(f'[{key}] Output image shape: {output_image.data.shape}')
                print(f'[{key}] Output image dtype: {output_image.data.dtype}')
                if output_metadata_str:
                    print(f'[{key}] Output image {output_metadata_str}')
            output_image.write(filepath)
