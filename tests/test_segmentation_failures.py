"""CPU-only regression tests: python -m unittest discover -s tests."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mrcfile
import numpy as np
from Ais.core import cli_fn


class SegmentationFailureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / 'input__test.mrc'
        self.volume = np.ones((2, 4, 4), dtype=np.float32)
        model = SimpleNamespace(input_shape=(None, None, None, 1), get_weights=lambda: [])
        self.se_model = SimpleNamespace(model=model, model_depth=1, apix=10.0,
                                        title='test', normalization='global_std', load=lambda *a, **k: None)
        self.prepared = dict(volume=self.volume, padding=(0, 0, 0, 0),
                             needs_resize=False, in_voxel_size=10.0)

    def run_worker(self, fail=False, overwrite=False, inputs=None, preprocess=None):
        class Model:
            output_shape = (None, None, None, 1)

            def set_weights(self, weights):
                pass

            def __call__(self, inputs, training=False):
                if fail:
                    raise RuntimeError('injected inference failure')
                return SimpleNamespace(numpy=lambda: np.ones_like(inputs))

        with patch.object(cli_fn, 'SEModel', return_value=self.se_model), \
             patch('keras.models.clone_model', return_value=Model()), \
             patch('keras.layers.Input', return_value=None), \
             patch.object(cli_fn, '_install_claim_cleanup'), \
             patch.object(cli_fn, '_preprocess_tomo', side_effect=preprocess,
                          return_value=self.prepared):
            cli_fn._segmentation_thread('test.scnm', inputs or ['input.mrc'],
                                        str(self.root), '', overwrite=overwrite, n_workers=1)

    def assert_failed(self, **kwargs):
        with self.assertRaises(SystemExit) as error:
            self.run_worker(**kwargs)
        self.assertEqual(error.exception.code, 1)
        self.assertFalse(self.output.exists())
        self.assertFalse(Path(str(self.output) + '.partial').exists())

    def test_inference_failure_then_retry(self):
        self.assert_failed(fail=True)
        self.run_worker()
        with mrcfile.open(self.output) as result:
            np.testing.assert_array_equal(result.data, self.volume * 255)
            self.assertEqual(float(result.voxel_size.x), 10.0)
        self.assertFalse(Path(str(self.output) + '.partial').exists())

    def test_preprocessing_failure(self):
        self.assert_failed(preprocess=RuntimeError('injected read failure'))

    def test_write_failure(self):
        with patch.object(mrcfile, 'new', side_effect=OSError('injected write failure')):
            self.assert_failed()

    def test_publish_failure(self):
        with patch.object(cli_fn.os, 'replace', side_effect=OSError('injected publish failure')):
            self.assert_failed()

    def test_failed_overwrite_preserves_previous_output(self):
        self.output.write_bytes(b'previous output')
        with self.assertRaises(SystemExit):
            self.run_worker(fail=True, overwrite=True)
        self.assertEqual(self.output.read_bytes(), b'previous output')
        self.assertFalse(Path(str(self.output) + '.partial').exists())

    def test_successful_inputs_survive_another_input_failure(self):
        def preprocess(path, *args):
            if path == 'bad.mrc':
                raise RuntimeError('injected read failure')
            return self.prepared
        with self.assertRaises(SystemExit):
            self.run_worker(inputs=['bad.mrc', 'input.mrc'], preprocess=preprocess)
        self.assertTrue(self.output.exists())
        self.assertFalse((self.root / 'bad__test.mrc').exists())

    def test_claim_is_exclusive_and_cleanup_preserves_final_output(self):
        partial = str(self.output) + '.partial'
        self.output.write_bytes(b'previous output')
        self.assertTrue(cli_fn._claim_output(partial))
        self.assertFalse(cli_fn._claim_output(partial))
        Path(partial).write_bytes(b'x' * 16384)
        cli_fn._drop_claimed_outputs()
        self.assertFalse(Path(partial).exists())
        self.assertEqual(self.output.read_bytes(), b'previous output')

    def test_publication_does_not_remove_a_sibling_claim(self):
        replace = os.replace
        partial = str(self.output) + '.partial'

        def publish(source, destination):
            replace(source, destination)
            Path(source).write_bytes(b'sibling claim')

        with patch.object(cli_fn.os, 'replace', side_effect=publish):
            self.run_worker()
        self.assertEqual(Path(partial).read_bytes(), b'sibling claim')
        self.assertNotIn(partial, cli_fn._claimed_outputs)

    def test_dispatch_propagates_worker_failure(self):
        (self.root / 'input.mrc').touch()
        for exitcode in (0, 1, -9):
            with self.subTest(exitcode=exitcode), patch.object(cli_fn.multiprocessing, 'Process') as process:
                process.return_value.exitcode = exitcode
                args = ('test.scnm', str(self.root / 'input.mrc'), str(self.root / 'out'), [0])
                if exitcode:
                    with self.assertRaises(SystemExit) as error:
                        cli_fn.dispatch_parallel_segment(*args)
                    self.assertEqual(error.exception.code, 1)
                else:
                    cli_fn.dispatch_parallel_segment(*args)
                process.return_value.join.assert_called_once()


if __name__ == '__main__':
    unittest.main()
