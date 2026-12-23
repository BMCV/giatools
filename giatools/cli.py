import argparse
import json
import types

from . import (
    image as _image,
    image_processor as _image_processor,
    typing as _T,
)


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

        .. command-output:: python -m examples.cli
            --verbose
            --input data/input4_uint8.png
            --output /tmp/output.png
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

        Example:

            The code in this example implements a tool that takes an input image with an arbitrary number of channels
            and a single-channel mask, and sets all pixel values to 0 where the mask is 0 too. The single-channel mask
            is broadcasted along the channel axis.

            .. literalinclude :: examples/cli_broadcast_axes.py

            .. command-output:: python -m examples.cli_broadcast_axes
                --params data/joint_axes_yx.json
                --image data/input5_uint8_cyx.tiff
                --mask data/input14_uint8_yx.tiff
                --output /tmp/output.tiff

            In the above example, a two-channel image is processed using a single-channel mask, processing each channel
            iteratively one-by-one (processing axes YX jointly). This behavior is induced by the parameters file
            data/joint_axes_yx.json that is passed in the above command line:

            .. literalinclude :: data/joint_axes_yx.json

            We can also process the axes YXC jointly by changing the JSON-encoded parameters, that are stored as
            data/joint_axes_yxc.json:

            .. literalinclude :: data/joint_axes_yxc.json

            The tool now employs array broadcasting to process the whole image jointly in a single iteration:

            .. command-output:: python -m examples.cli_broadcast_axes
                --params data/joint_axes_yxc.json
                --image data/input5_uint8_cyx.tiff
                --mask data/input14_uint8_yx.tiff
                --output /tmp/output.tiff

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

    def create_processor(self) -> _image_processor.ImageProcessor:
        """
        Create a :py:class:`giatools.image_processor.BroadcastingImageProcessor` with the input images parsed from
        the command line. The image processor is returned and made available via the :py:attr:`processor` attribute.

        The command line arguments are obtained via the :py:meth:`parse_args` method unless the :py:attr:`args`
        attribute is already populated (which has precedence).

        Inputs are broadcast only along their registered `broadcast_axes`. Broadcast NumPy views are read-only.
        Manually supplied input images must already have the same axes.

        Output metadata comes from the first input image. Its original axis order is used for output, with any
        missing non-singleton output axes appended.

        Raises:
            ValueError: If output shape is undetermined or input axes or dimensions are incompatible.
        """
        args = self.args or self.parse_args()
        assert self.args is not None  # sanity check
        self.processor = _image_processor.BroadcastingImageProcessor(
            self._broadcast_axes,
            **args.input_images,
        )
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
