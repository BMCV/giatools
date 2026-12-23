import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock

import numpy as np

import giatools.cli
import giatools.image
import giatools.typing as _T

from ..tools import (
    minimum_python_version,
    random_io_test,
)


def _threshold(image1: np.ndarray, image2: _T.Optional[np.ndarray]) -> np.ndarray:
    if image2 is None:
        return image1 > image1.mean()
    else:
        return image1 > image2


if __name__ == '__main__':
    try:
        import coverage
        coverage.process_startup()
    except ImportError:
        pass

    tool = giatools.cli.ToolBaseplate('ToolBaseplate Test', params_required=False)
    tool.add_input_image('input2', required=False, broadcast_axes='C')
    tool.add_input_image('input1')
    tool.add_output_image('output')
    tool.parse_args()

    if tool.args.params is not None:
        print(tool.args.params)

    for proc in tool.run('YX', output_dtype_hint='binary'):
        if 'input2' in tool.args.input_images:
            proc['output'] = _threshold(proc['input1'].data, proc['input2'].data)
        else:
            proc['output'] = _threshold(proc['input1'].data, None)


class ToolBaseplate__cli(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.test_dir = pathlib.Path(__file__).parent.parent.parent
        os.environ['COVERAGE_PROCESS_START'] = '.coveragerc'

    def _run_cli(self, *extra_args: str, check_success: bool = True, **kwargs) -> subprocess.CompletedProcess:
        kwargs = dict(kwargs)
        kwargs.setdefault('capture_output', True)
        kwargs.setdefault('text', True)
        kwargs.setdefault('check', False)
        result = subprocess.run(
            [
                sys.executable, '-m', __name__, *extra_args,
            ],
            cwd=str(self.test_dir),
            **kwargs
        )
        if result.stderr:
            print(result.stderr)
        if check_success:
            self.assertEqual(result.stderr, '')
            self.assertEqual(result.returncode, 0)
        return result

    def test__help(self):
        result = self._run_cli('--help')
        for token in (
            'ToolBaseplate Test',
            '--input1 INPUT1',
            '--input2 INPUT2',
            '--output OUTPUT',
            '--params PARAMS',
            '--verbose',
        ):
            self.assertIn(token, result.stdout)

    @minimum_python_version(3, 11)
    def test__two_inputs(self):
        with tempfile.TemporaryDirectory() as temp_path:
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            result = self._run_cli(
                '--input1', 'tests/data/input4_uint8.png',
                '--input2', 'tests/data/input4_uint8.jpg',
                '--output', output_filepath,
            )
            output_image = giatools.image.Image.read(output_filepath, normalize_axes=None)
            expected_image_data = _threshold(
                giatools.image.Image.read('tests/data/input4_uint8.png', normalize_axes=None).data,
                giatools.image.Image.read('tests/data/input4_uint8.jpg', normalize_axes=None).data,
            ).astype(np.uint8) * 255
            np.testing.assert_array_equal(output_image.data, expected_image_data)
            self.assertEqual(output_image.axes, 'YXC')
            self.assertEqual(result.stdout, '')

    @minimum_python_version(3, 11)
    def test__single_channel_mask(self):
        """
        A single-channel mask is broadcast across the input image channels.
        """
        with tempfile.TemporaryDirectory() as temp_path:
            # Create the single-channel mask input.
            mask_filepath = str(pathlib.Path(temp_path) / 'mask.png')
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            mask = np.arange(100, dtype=np.uint8).reshape(10, 10)
            giatools.image.Image(mask, axes='YX').write(mask_filepath)

            # Run the CLI with a multichannel image and the broadcast mask.
            self._run_cli(
                '--input1', 'tests/data/input4_uint8.png',
                '--input2', mask_filepath,
                '--output', output_filepath,
            )

            # Verify that the threshold operation was applied to every channel.
            input_image = giatools.image.Image.read('tests/data/input4_uint8.png', normalize_axes=None)
            output_image = giatools.image.Image.read(output_filepath, normalize_axes=None)
            expected = (input_image.data > mask[..., None]).astype(np.uint8) * 255
            np.testing.assert_array_equal(output_image.data, expected)
            self.assertEqual(output_image.axes, 'YXC')

    @minimum_python_version(3, 11)
    def test__one_input(self):
        with tempfile.TemporaryDirectory() as temp_path:
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            result = self._run_cli(
                '--input1', 'tests/data/input4_uint8.png',
                '--output', output_filepath,
            )
            input_image = giatools.image.Image.read('tests/data/input4_uint8.png', normalize_axes=None)
            output_image = giatools.image.Image.read(output_filepath, normalize_axes=None)
            expected_image_data = np.stack(
                [
                    _threshold(input_image.data[:, :, ch], None) for ch in range(input_image.shape[2])
                ],
                axis=2,
            ).astype(np.uint8) * 255
            np.testing.assert_array_equal(output_image.data, expected_image_data)
            self.assertEqual(output_image.axes, 'YXC')
            self.assertEqual(result.stdout, '')

    @minimum_python_version(3, 11)
    def test__verbose(self):
        with tempfile.TemporaryDirectory() as temp_path:
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            result = self._run_cli(
                '--verbose',
                '--input1', 'tests/data/input4_uint8.png',
                '--input2', 'tests/data/input4_uint8.jpg',
                '--output', output_filepath,
            )
            stdout_lines = result.stdout.splitlines()
            for key in ('input1', 'input2'):  # verify that each input image was read only once
                self.assertEqual(
                    sum(1 for line in stdout_lines if line == f'[{key}] Input image axes: YXC'), 1,
                )
                self.assertEqual(
                    sum(1 for line in stdout_lines if line == f'[{key}] Input image shape: (10, 10, 3)'), 1,
                )
            for key in ('output',):  # verify that each output image was written only once
                self.assertEqual(
                    sum(1 for line in stdout_lines if line == f'[{key}] Output image axes: YXC'), 1,
                )

    @minimum_python_version(3, 11)
    def test__params(self):
        with tempfile.TemporaryDirectory() as temp_path:
            params_filepath = str(pathlib.Path(temp_path) / 'params.json')
            params = dict(key1='value', key2=12)
            with open(params_filepath, 'w') as params_fp:
                json.dump(params, params_fp)
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            result = self._run_cli(
                '--params', params_filepath,
                '--input1', 'tests/data/input4_uint8.png',
                '--input2', 'tests/data/input4_uint8.jpg',
                '--output', output_filepath,
            )
            self.assertEqual(result.stdout.strip('\n'), str(params))


class ToolBaseplate(unittest.TestCase):

    @minimum_python_version(3, 11)
    def test__zarr_broadcast_is_lazy(self):
        """
        Broadcast Zarr inputs remain lazy until their output is read.
        """
        import dask.array as da
        from dask.callbacks import Callback

        # Prepare Zarr-backed image and mask data.
        data = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
        mask = (np.arange(4 * 5).reshape(4, 5) % 2).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temp_path:
            image_path = str(pathlib.Path(temp_path) / 'image.zarr')
            mask_path = str(pathlib.Path(temp_path) / 'mask.zarr')
            output_path = str(pathlib.Path(temp_path) / 'output.zarr')
            giatools.image.Image(data, axes='ZYX').write(image_path)
            giatools.image.Image(mask, axes='YX').write(mask_path)

            # Parse both inputs and broadcast the mask over Z.
            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('mask', broadcast_axes='Z')
            tool.add_input_image('image')
            tool.add_output_image('output')
            argv = ['tool', '--mask', mask_path, '--image', image_path, '--output', output_path]
            with unittest.mock.patch('sys.argv', argv):
                args = tool.parse_args()

            # Verify lazy inputs and the absence of tasks during processor creation.
            self.assertEqual(args.input_images['mask'].original_axes, 'YX')
            self.assertEqual(args.input_images['image'].original_axes, 'ZYX')
            self.assertIsInstance(args.input_images['mask'].data, da.Array)
            tasks = list()
            with Callback(pretask=lambda key, dsk, state: tasks.append(key)):
                processor = tool.create_processor()
            self.assertEqual(tasks, [])
            self.assertIsInstance(processor.inputs['mask'].data, da.Array)

            # Process lazily and verify the written result.
            for section in processor.process('YX'):
                section['output'] = section['image'].data * section['mask'].data
            tool.write_output_images()
            output = giatools.image.Image.read(output_path, normalize_axes=None)
            self.assertEqual(output.axes, 'YXZ')
            np.testing.assert_array_equal(output.data.compute(), np.moveaxis(data * mask, 0, -1))

    @minimum_python_version(3, 11)
    def test__normalized_file_axes_match_for_processing(self):
        """
        Inputs with different original axes normalize to a common processor shape.
        """
        with tempfile.TemporaryDirectory() as temp_path:
            # Create inputs with different original axes.
            image_path = str(pathlib.Path(temp_path) / 'image.zarr')
            mask_path = str(pathlib.Path(temp_path) / 'mask.zarr')
            giatools.image.Image(np.zeros((1, 4, 5), dtype=np.uint8), axes='CYX').write(image_path)
            giatools.image.Image(np.zeros((4, 5), dtype=np.uint8), axes='YX').write(mask_path)

            # Parse the input files without broadcasting.
            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('image')
            tool.add_input_image('mask')
            with unittest.mock.patch('sys.argv', ['tool', '--image', image_path, '--mask', mask_path]):
                args = tool.parse_args()

            # Verify that normalization retains the original axes and provides a common shape.
            self.assertEqual(args.input_images['image'].original_axes, 'CYX')
            self.assertEqual(args.input_images['mask'].original_axes, 'YX')
            self.assertEqual(args.input_images['image'].axes, args.input_images['mask'].axes)
            self.assertEqual(args.input_images['image'].shape, args.input_images['mask'].shape)

            # Verify that processor creation succeeds with normalized inputs.
            processor = tool.create_processor()
            self.assertEqual(processor.inputs['image'].shape, args.input_images['image'].shape)
            self.assertEqual(processor.inputs['mask'].shape, args.input_images['mask'].shape)

    @minimum_python_version(3, 11)
    def test__broadcast_preserves_section_metadata(self):
        """
        Broadcasting an input image preserves metadata and original axes in processing sections.
        """
        # Prepare an image and a channel-broadcasted mask with distinct metadata.
        data = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        mask = np.arange(2 * 1 * 4 * 5).reshape(2, 1, 4, 5) % 2
        image = giatools.image.Image(data, axes='TCYX', original_axes='TCYX')
        mask_image = giatools.image.Image(mask, axes='TCYX', original_axes='TYX')
        image.metadata.unit = 'um'
        mask_image.metadata.unit = 'nm'

        for joint_axes in ('YX', 'CYX', 'XYC'):
            with self.subTest(joint_axes=joint_axes):
                # Configure the processor for the broadcasted mask.
                tool = giatools.cli.ToolBaseplate(params_required=False)
                tool.add_input_image('mask', broadcast_axes='C')
                tool.add_input_image('image')
                tool.args = types.SimpleNamespace(
                    input_images=dict(
                        mask=mask_image,
                        image=image,
                    )
                )

                # Verify metadata and broadcast dimensions for every processing section.
                for section in tool.run(joint_axes, write_output_images=False):
                    self.assertEqual(section['mask'].axes, joint_axes)
                    self.assertEqual(
                        section['mask'].original_axes,
                        'YX' if 'C' not in joint_axes else 'CYX',
                    )
                    self.assertIs(section['mask'].metadata, mask_image.metadata)
                    self.assertIs(section['image'].metadata, image.metadata)
                    self.assertFalse(section['mask'].data.flags.writeable)
                    if 'C' in joint_axes:
                        self.assertEqual(section['mask'].shape[joint_axes.index('C')], 1)
                    section['output'] = section['image'].data * section['mask'].data

                # Verify output shape, metadata, and values.
                np.testing.assert_array_equal(tool.processor.outputs['output'].data, data * mask)
                self.assertIs(tool.args.input_images['mask'], mask_image)
                self.assertEqual(mask_image.shape, (2, 1, 4, 5))
                self.assertEqual(tool.processor.outputs['output'].original_axes, 'TYXC')
                self.assertEqual(tool.processor.outputs['output'].metadata, mask_image.metadata)

    @minimum_python_version(3, 11)
    def test__broadcast_multiple_singleton_axes(self):
        """
        An input can broadcast across multiple singleton axes.
        """
        # Prepare an image and a mask with singleton dimensions on all broadcast axes.
        image = giatools.image.Image(np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5), axes='TCYX')
        mask = giatools.image.Image(np.arange(5).reshape(1, 1, 1, 5), axes='TCYX')

        # Broadcast the mask over time, channel, and y-like axes.
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='TCY')
        tool.add_input_image('image')
        tool.args = types.SimpleNamespace(input_images=dict(mask=mask, image=image))
        for section in tool.run('YX', write_output_images=False):
            section['output'] = section['image'].data + section['mask'].data

        # Verify the combined output retains the image values.
        np.testing.assert_array_equal(tool.processor.outputs['output'].data, image.data + mask.data)

    @minimum_python_version(3, 11)
    def test__different_inputs_determine_different_axes(self):
        """
        Different inputs can determine different output axes.
        """
        # Prepare inputs that determine the channel axis and y axis independently.
        first = giatools.image.Image(np.arange(12).reshape(1, 3, 4), axes='CYX', original_axes='YX')
        second = giatools.image.Image(np.arange(8).reshape(2, 1, 4), axes='CYX', original_axes='CX')
        with tempfile.TemporaryDirectory() as temp_path:
            output_path = str(pathlib.Path(temp_path) / 'output.tiff')

            # Configure both inputs with disjoint broadcast constraints.
            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('first', broadcast_axes='C')
            tool.add_input_image('second', broadcast_axes='Y')
            tool.args = types.SimpleNamespace(
                input_images=dict(first=first, second=second),
                output_filepaths=dict(output=output_path),
                verbose=False,
            )

            # Process and write the combined output.
            for section in tool.run('YX'):
                section['output'] = section['first'].data + section['second'].data

            # Verify the resolved axis order and combined values.
            output = giatools.image.Image.read(output_path, normalize_axes=None)
            self.assertEqual(output.axes, 'YXC')
            np.testing.assert_array_equal(output.data, np.moveaxis(first.data + second.data, 0, -1))
            self.assertEqual(first.original_axes, 'YX')

    def test__broadcast_rejects_incompatible_inputs(self):
        """
        Reject inputs with incompatible or undetermined broadcast axes.
        """
        # Verify incompatible shapes, axes, and broadcast declarations.
        image = giatools.image.Image(np.zeros((2, 3, 4, 5)), axes='TCYX')
        for shape, axes, broadcast, error in (
            ((2, 1, 4, 5), 'TCYX', '', 'non-broadcast axis "C"'),
            ((2, 1, 4, 6), 'TCYX', 'C', 'non-broadcast axis "X"'),
            ((2, 2, 4, 5), 'TCYX', 'C', 'cannot be broadcast along axis "C"'),
            ((2, 1, 4, 5), 'TZYX', 'C', 'same axes'),
            ((1, 1, 4, 5), 'TCYX', 'C', 'non-broadcast axis "T"'),
        ):
            with self.subTest(shape=shape, axes=axes, broadcast=broadcast, error=error):
                tool = giatools.cli.ToolBaseplate(params_required=False)
                tool.add_input_image('image')
                tool.add_input_image('mask', broadcast_axes=broadcast)
                tool.args = types.SimpleNamespace(
                    input_images=dict(
                        image=image,
                        mask=giatools.image.Image(np.zeros(shape), axes=axes),
                    )
                )
                with self.assertRaisesRegex(ValueError, error):
                    tool.create_processor()

        # Verify that a broadcast axis absent from the input images is rejected.
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('image')
        tool.add_input_image('mask', broadcast_axes='C')
        tool.args = types.SimpleNamespace(
            input_images=dict(
                image=giatools.image.Image(np.zeros((2, 3)), axes='YX'),
                mask=giatools.image.Image(np.zeros((2, 3)), axes='YX'),
            )
        )
        with self.assertRaisesRegex(ValueError, 'no axes required'):
            tool.create_processor()

    def test__broadcast_does_not_determine_output_shape(self):
        """
        A broadcast input alone cannot determine an output axis size.
        """
        # Verify that an absent non-broadcast input leaves an axis undetermined.
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='Y')
        tool.add_input_image('image', required=False)
        tool.args = types.SimpleNamespace(input_images={'mask': giatools.image.Image(np.zeros((2, 3)), axes='YX')})
        with self.assertRaisesRegex(ValueError, 'No input determines axis "Y"'):
            tool.create_processor()

        # Verify that a present optional input must remain compatible with the broadcast axis.
        tool.args.input_images['image'] = giatools.image.Image(np.zeros((1, 3)), axes='YX')
        with self.assertRaisesRegex(ValueError, 'cannot be broadcast'):
            tool.create_processor()

        # Verify that an axis broadcast by every input has no determined output size.
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('first', broadcast_axes='C')
        tool.add_input_image('second', broadcast_axes='C')
        tool.args = types.SimpleNamespace(input_images={
            'first': giatools.image.Image(np.zeros((1, 2, 3)), axes='CYX'),
            'second': giatools.image.Image(np.zeros((1, 2, 3)), axes='CYX'),
        })
        with self.assertRaisesRegex(ValueError, 'No input determines axis "C"'):
            tool.create_processor()

    @minimum_python_version(3, 11)
    @random_io_test(shape=(10, 10), dtype=bool, ext='tiff')
    def test__preserve__bool(self, filepath, data):
        output_filepath = str(pathlib.Path(filepath).parent / 'output.tiff')
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('input')
        tool.add_output_image('output')
        tool.args = types.SimpleNamespace(
            params=None,
            verbose=False,
            input_filepaths={'input': filepath},
            input_images={'input': giatools.image.Image(data, axes='YX', original_axes='YX')},
            output_filepaths={'output': output_filepath},
            raw_args=types.SimpleNamespace(),
        )
        for section in tool.run('YX', output_dtype_hint='preserve'):
            section['output'] = section['input'].data
