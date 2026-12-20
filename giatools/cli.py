import argparse
import json
import types

import numpy as _np

from . import (
    image as _image,
    image_processor as _image_processor,
    typing as _T,
)


def _broadcast_images(
    destination_shape: _T.Tuple[int, ...],
    images: _T.List[_image.Image],
) -> _T.List[_image.Image]:
    broadcast_images = []
    for image in images:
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
        broadcast_images.append(image)
    return broadcast_images


def _broadcast_input_images(
    input_images: _T.Dict[str, _image.Image],
    broadcast_axes: _T.Dict[str, str],
    destination_shape: _T.Tuple[int, ...],
) -> _T.Dict[str, _image.Image]:
    # Prioritize inputs with fewer broadcast axes for output metadata.
    ordered_keys = sorted(input_images, key=lambda key: len(broadcast_axes.get(key, '')))

    # Check that every requested axis exists and every size difference is broadcastable.
    for key in ordered_keys:
        image = input_images[key]
        axes = broadcast_axes.get(key, '')
        if not set(axes).issubset(image.axes):
            raise ValueError(f'Input image "{key}" has no axes required by broadcast_axes "{axes}".')
        for axis, source, target in zip(image.axes, image.shape, destination_shape):
            if source != target and (axis not in axes or source != 1):
                raise ValueError(f'Input image "{key}" cannot be broadcast along axis "{axis}".')

    # Expand images to the resolved output shape.
    images = dict(zip(
        ordered_keys,
        _broadcast_images(destination_shape, [input_images[key] for key in ordered_keys]),
    ))

    # Preserve the selected reference image metadata and represent expanded output axes.
    reference = images[ordered_keys[0]]
    if reference.original_axes is not None:
        missing_axes = ''.join(
            axis for axis, size in zip(reference.axes, destination_shape)
            if size != 1 and axis not in reference.original_axes
        )
        if missing_axes:
            images[ordered_keys[0]] = _image.Image(
                reference.data, axes=reference.axes, metadata=reference.metadata,
                original_axes=reference.original_axes + missing_axes,
            )
    return images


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
        self._broadcast_axes = dict()

    def _require_unused_key(self, key: str):
        if key in self.input_keys or key in self.output_keys:
            raise ValueError(f'Key "{key}" already exists.')

    def add_input_image(self, key: str, required: bool = True, broadcast_axes: str = ''):
        """
        Add a named input image argument to the parser.

        Singleton dimensions of an image may be broadcast only along axes named in `broadcast_axes`. For each axis,
        its output size is determined by the provided inputs that do not broadcast that axis; at least one such input
        is required, and their sizes must agree. Input files are normalized when read, so their original axes may
        differ (e.g., YX and YXC). Broadcasting does not modify the image in `args.input_images`.

        Example::

            tool.add_input_image('mask', broadcast_axes='C')
            tool.add_input_image('image')
            tool.add_output_image('output')
            for section in tool.run('YX'):
                section['output'] = section['image'].data * (
                    section['mask'].data != 0
                )

        Raises:
            ValueError: If the key is already used or `broadcast_axes` contains invalid or duplicate axes.
        """
        self._require_unused_key(key)
        if not isinstance(broadcast_axes, str) or len(set(broadcast_axes)) != len(broadcast_axes):
            raise ValueError('broadcast_axes must be a string of unique axes.')
        if not set(broadcast_axes).issubset(_image.default_normalized_axes):
            raise ValueError(f'broadcast_axes must contain only axes in "{_image.default_normalized_axes}".')
        self.input_keys.append(key)
        self._broadcast_axes[key] = broadcast_axes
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
        The shape of the output images, determined from the input images.

        For each axis, the size is determined by the provided images that do not list that axis in `broadcast_axes`.
        Their sizes must agree, and at least one such image must be provided for every axis.

        Raises:
            ValueError: If input axes differ, an axis has no size reference, or reference sizes differ.
        """
        args = self.args or self.parse_args()
        images = args.input_images
        if not images:
            raise ValueError('Output shape is undetermined: At least one input image must be provided.')
        axes = next(iter(images.values())).axes
        if any(image.axes != axes for image in images.values()):
            raise ValueError('All input images must have the same axes.')
        shape = []
        for index, axis in enumerate(axes):
            sizes = {image.shape[index] for key, image in images.items()
                     if axis not in self._broadcast_axes.get(key, '')}
            if not sizes:
                raise ValueError(f'Output shape is undetermined: No input determines axis "{axis}".')
            if len(sizes) != 1:
                raise ValueError(f'Input sizes for non-broadcast axis "{axis}" must match.')
            shape.append(sizes.pop())
        return tuple(shape)

    def create_processor(self) -> _image_processor.ImageProcessor:
        """
        Create a :py:class:`giatools.image_processor.ImageProcessor` with the input images parsed from the command
        line. The :py:class:`giatools.image_processor.ImageProcessor` is returned and also made available via the
        :py:attr:`processor` attribute.

        The command line arguments are obtained via the :py:meth:`parse_args` method unless the :py:attr:`args`
        attribute is already populated (which has precedence).

        Inputs are broadcast only along their registered `broadcast_axes`. Broadcast NumPy views are read-only.
        Manually supplied input images must already have the same axes.

        Output metadata comes from the first input with the fewest broadcast axes. Its original axis order is used
        for output, with any missing non-singleton output axes appended.

        Raises:
            ValueError: If output shape is undetermined or input axes or dimensions are incompatible.
        """
        args = self.args or self.parse_args()
        assert self.args is not None  # sanity check
        input_images = _broadcast_input_images(args.input_images, self._broadcast_axes, self.output_shape)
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
