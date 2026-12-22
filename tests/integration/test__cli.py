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
        with tempfile.TemporaryDirectory() as temp_path:
            mask_filepath = str(pathlib.Path(temp_path) / 'mask.png')
            output_filepath = str(pathlib.Path(temp_path) / 'output.png')
            mask = np.arange(100, dtype=np.uint8).reshape(10, 10)
            giatools.image.Image(mask, axes='YX').write(mask_filepath)
            self._run_cli(
                '--input1', 'tests/data/input4_uint8.png',
                '--input2', mask_filepath,
                '--output', output_filepath,
            )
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
        import dask.array as da
        from dask.callbacks import Callback

        data = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
        mask = (np.arange(4 * 5).reshape(4, 5) % 2).astype(np.uint8)
        with tempfile.TemporaryDirectory() as temp_path:
            image_path = str(pathlib.Path(temp_path) / 'image.zarr')
            mask_path = str(pathlib.Path(temp_path) / 'mask.zarr')
            output_path = str(pathlib.Path(temp_path) / 'output.zarr')
            giatools.image.Image(data, axes='ZYX').write(image_path)
            giatools.image.Image(mask, axes='YX').write(mask_path)

            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('mask', broadcast_axes='Z')
            tool.add_input_image('image')
            tool.add_output_image('output')
            argv = ['tool', '--mask', mask_path, '--image', image_path, '--output', output_path]
            with unittest.mock.patch('sys.argv', argv):
                args = tool.parse_args()
            self.assertEqual(args.input_images['mask'].original_axes, 'YX')
            self.assertEqual(args.input_images['image'].original_axes, 'ZYX')
            self.assertIsInstance(args.input_images['mask'].data, da.Array)
            tasks = list()
            with Callback(pretask=lambda key, dsk, state: tasks.append(key)):
                processor = tool.create_processor()
            self.assertEqual(tasks, [])
            self.assertIsInstance(processor.inputs['mask'].data, da.Array)
            for section in processor.process('YX'):
                section['output'] = section['image'].data * section['mask'].data
            tool.write_output_images()
            output = giatools.image.Image.read(output_path, normalize_axes=None)
            self.assertEqual(output.axes, 'YXZ')
            np.testing.assert_array_equal(output.data.compute(), np.moveaxis(data * mask, 0, -1))

    @minimum_python_version(3, 11)
    def test__normalized_file_axes_can_differ_without_broadcast(self):
        with tempfile.TemporaryDirectory() as temp_path:
            image_path = str(pathlib.Path(temp_path) / 'image.zarr')
            mask_path = str(pathlib.Path(temp_path) / 'mask.zarr')
            giatools.image.Image(np.zeros((1, 4, 5), dtype=np.uint8), axes='CYX').write(image_path)
            giatools.image.Image(np.zeros((4, 5), dtype=np.uint8), axes='YX').write(mask_path)
            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('image')
            tool.add_input_image('mask')
            with unittest.mock.patch('sys.argv', ['tool', '--image', image_path, '--mask', mask_path]):
                args = tool.parse_args()
            self.assertEqual(args.input_images['image'].original_axes, 'CYX')
            self.assertEqual(args.input_images['mask'].original_axes, 'YX')
            self.assertEqual(args.input_images['image'].axes, args.input_images['mask'].axes)
            self.assertEqual(args.input_images['image'].shape, args.input_images['mask'].shape)
            tool.create_processor()

    @minimum_python_version(3, 11)
    def test__broadcast(self):
        data = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        mask = np.arange(2 * 1 * 4 * 5).reshape(2, 1, 4, 5) % 2
        image = giatools.image.Image(data, axes='TCYX', original_axes='TCYX')
        mask_image = giatools.image.Image(mask, axes='TCYX', original_axes='TYX')
        image.metadata.unit = 'um'
        mask_image.metadata.unit = 'nm'
        for joint_axes in ('YX', 'CYX', 'XYC'):
            with self.subTest(joint_axes=joint_axes):
                tool = giatools.cli.ToolBaseplate(params_required=False)
                tool.add_input_image('mask', broadcast_axes='C')
                tool.add_input_image('image')
                tool.args = types.SimpleNamespace(
                    input_images=dict(
                        mask=mask_image,
                        image=image,
                    )
                )
                for section in tool.run(joint_axes, write_output_images=False):
                    section['output'] = section['image'].data * section['mask'].data
                np.testing.assert_array_equal(tool.processor.outputs['output'].data, data * mask)
                self.assertIs(tool.args.input_images['mask'], mask_image)
                self.assertEqual(mask_image.shape, (2, 1, 4, 5))
                self.assertFalse(tool.processor.inputs['mask'].data.flags.writeable)
                self.assertIs(tool.processor.inputs['mask'].metadata, mask_image.metadata)
                self.assertEqual(tool.processor.destination_shape, data.shape)
                self.assertEqual(tool.processor.image0.metadata, mask_image.metadata)
                self.assertEqual(tool.processor.outputs['output'].original_axes, 'TYXC')
                self.assertEqual(tool.processor.outputs['output'].metadata, mask_image.metadata)

    @minimum_python_version(3, 11)
    def test__broadcast_multiple_singleton_axes(self):
        image = giatools.image.Image(np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5), axes='TCYX')
        mask = giatools.image.Image(np.arange(5).reshape(1, 1, 1, 5), axes='TCYX')
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='TCY')
        tool.add_input_image('image')
        tool.args = types.SimpleNamespace(input_images=dict(mask=mask, image=image))
        for section in tool.run('YX', write_output_images=False):
            section['output'] = section['image'].data + section['mask'].data
        np.testing.assert_array_equal(tool.processor.outputs['output'].data, image.data + mask.data)

    @minimum_python_version(3, 11)
    def test__different_inputs_determine_different_axes(self):
        first = giatools.image.Image(np.arange(12).reshape(1, 3, 4), axes='CYX', original_axes='YX')
        second = giatools.image.Image(np.arange(8).reshape(2, 1, 4), axes='CYX', original_axes='CX')
        with tempfile.TemporaryDirectory() as temp_path:
            output_path = str(pathlib.Path(temp_path) / 'output.tiff')
            tool = giatools.cli.ToolBaseplate(params_required=False)
            tool.add_input_image('first', broadcast_axes='C')
            tool.add_input_image('second', broadcast_axes='Y')
            tool.args = types.SimpleNamespace(
                input_images=dict(first=first, second=second),
                output_filepaths=dict(output=output_path),
                verbose=False,
            )
            for section in tool.run('YX'):
                section['output'] = section['first'].data + section['second'].data
            output = giatools.image.Image.read(output_path, normalize_axes=None)
            self.assertEqual(output.axes, 'YXC')
            np.testing.assert_array_equal(output.data, np.moveaxis(first.data + second.data, 0, -1))
            self.assertEqual(first.original_axes, 'YX')

    def test__broadcast_rejects_incompatible_inputs(self):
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

        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('image')
        tool.add_input_image('mask', broadcast_axes='C')
        tool.args = types.SimpleNamespace(input_images={
            'image': giatools.image.Image(np.zeros((2, 3)), axes='YX'),
            'mask': giatools.image.Image(np.zeros((2, 3)), axes='YX'),
        })
        with self.assertRaisesRegex(ValueError, 'no axes required'):
            tool.create_processor()

    def test__broadcast_does_not_determine_output_shape(self):
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='Y')
        tool.add_input_image('image', required=False)
        tool.args = types.SimpleNamespace(input_images={'mask': giatools.image.Image(np.zeros((2, 3)), axes='YX')})
        with self.assertRaisesRegex(ValueError, 'No input determines axis "Y"'):
            tool.create_processor()
        tool.args.input_images['image'] = giatools.image.Image(np.zeros((1, 3)), axes='YX')
        with self.assertRaisesRegex(ValueError, 'cannot be broadcast'):
            tool.create_processor()

        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('first', broadcast_axes='C')
        tool.add_input_image('second', broadcast_axes='C')
        tool.args = types.SimpleNamespace(input_images={
            'first': giatools.image.Image(np.zeros((1, 2, 3)), axes='CYX'),
            'second': giatools.image.Image(np.zeros((1, 2, 3)), axes='CYX'),
        })
        with self.assertRaisesRegex(ValueError, 'No input determines axis "C"'):
            tool.create_processor()

    def test__non_broadcast_inputs_must_match(self):
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='Y')
        tool.add_input_image('image')
        tool.add_input_image('other')
        tool.args = types.SimpleNamespace(input_images={
            'mask': giatools.image.Image(np.zeros((1, 3)), axes='YX'),
            'image': giatools.image.Image(np.zeros((2, 3)), axes='YX'),
            'other': giatools.image.Image(np.zeros((3, 3)), axes='YX'),
        })
        with self.assertRaisesRegex(ValueError, 'non-broadcast axis'):
            tool.create_processor()

    def test__destination_shape_tracks_input_axes(self):
        tool = giatools.cli.ToolBaseplate(params_required=False)
        tool.add_input_image('mask', broadcast_axes='Y')
        tool.add_input_image('image')
        tool.add_input_image('other')
        tool.args = types.SimpleNamespace(input_images={
            'mask': giatools.image.Image(np.zeros((1, 3)), axes='YX'),
            'image': giatools.image.Image(np.zeros((2, 3)), axes='YX'),
            'other': giatools.image.Image(np.zeros((2, 3)), axes='YX'),
        })
        processor = tool.create_processor()
        self.assertEqual(processor.destination_shape, (2, 3))
        tool.args.input_images['other'] = giatools.image.Image(np.zeros((2, 3)), axes='XY')
        with self.assertRaisesRegex(ValueError, 'same axes'):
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
