"""Cache identity, immutable publication and corruption are checked independently."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from medlens.retrieval.vector_cache import VectorCache, CacheError, _batch_order, build_cached_embeddings
from medlens import storage
from storage_helpers import directory_link


class VectorCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.cache=VectorCache(self.root/'cache',{'model':'one'},{'tokenizer':'one'})
        self.ids=[101,1000,102];self.vector=np.zeros(768,np.float32);self.vector[0]=1

    def test_model_tokenizer_input_and_device_are_cache_boundaries(self):
        self.cache.put(self.ids,self.vector)
        for policy,tokenizer in [({'model':'two'},{'tokenizer':'one'}),({'model':'one','device':'cpu'},{'tokenizer':'one'}),({'model':'one'},{'tokenizer':'two'})]:
            self.assertIsNone(VectorCache(self.root/'cache',policy,tokenizer).get(self.ids))
        self.assertIsNone(self.cache.get([101,2000,102]))
        np.testing.assert_array_equal(self.cache.get(self.ids),self.vector)

    def test_cpu_groups_only_misses_and_restores_duplicate_window_order(self):
        policy = {"device": "cpu", "batch_size": 2}
        cache = VectorCache(self.root / "vectors", policy, {})
        ids = [[101] + [i] * size + [102] for i, size in enumerate([8, 2, 6, 3, 5], 1)]
        windows = [*ids, ids[1]]
        rows = [dict(input_ids=seq, window_id=str(i), pmid="1", text_version_id="v1")
                for i, seq in enumerate(windows)]
        manifest = {"tokenizer": {}, "artifact_id": "test"}
        (self.root / "manifest.json").write_text(json.dumps(manifest))

        def encode(sequences):
            return np.stack([np.roll(self.vector, seq[1]) for seq in sequences]), {}

        cache.put(ids[4], encode([ids[4]])[0][0])
        encoder = Mock(info=policy, tokenizer_info={})
        encoder.encode.side_effect = encode
        with patch("medlens.retrieval.vector_cache.load_windows", return_value=(manifest, rows)):
            cold = build_cached_embeddings(self.root, cache, lambda: encoder, self.root / "cold")
            warm = build_cached_embeddings(self.root, cache, None, self.root / "warm")
        encoder.encode.assert_called_once_with([ids[1], ids[3], ids[2], ids[0]])
        self.assertEqual(cold["measurements"]["encoded_inputs"], 4)
        self.assertEqual(warm["measurements"]["cache_hit_inputs"], 5)
        self.assertEqual(cold["vectors_sha256"], warm["vectors_sha256"])
        np.testing.assert_array_equal(np.load(self.root / "cold/vectors.npy"), encode(windows)[0])

    def test_partial_batch_minimizes_padding_and_preserves_ties_and_mps(self):
        unique = {n: [0] * n for n in (10, 11, 100)}
        cpu = {"device": "cpu", "batch_size": 2}
        self.assertEqual(_batch_order([11, 100, 10], unique, cpu), [10, 11, 100])
        self.assertEqual(_batch_order([11, 10, 100], unique, cpu), [11, 10, 100])
        self.assertEqual(_batch_order([11, 100, 10], unique, {**cpu, "device": "mps"}), [11, 100, 10])
        self.assertEqual(_batch_order([100, 10], unique, cpu), [100, 10])
        self.assertEqual(_batch_order([], unique, cpu), [])

    def test_corruption_is_not_silently_recomputed_or_overwritten(self):
        self.cache.put(self.ids,self.vector);key=self.cache.key(self.ids);path=self.root/'cache'/key[:2]/(key+'.bin')
        data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
        with self.assertRaises(CacheError):self.cache.get(self.ids)
        with self.assertRaises(CacheError):self.cache.put(self.ids,self.vector)
        self.assertEqual(path.read_bytes(),bytes(data))

    def test_small_numeric_variation_keeps_original_but_conflict_fails(self):
        self.cache.put(self.ids,self.vector);close=self.vector.copy();close[10]=1e-7
        made,delta=self.cache.put(self.ids,close);self.assertFalse(made);self.assertGreater(delta,0)
        np.testing.assert_array_equal(self.cache.get(self.ids),self.vector)
        other=np.roll(self.vector,1)
        with self.assertRaises(CacheError):self.cache.put(self.ids,other)
        np.testing.assert_array_equal(self.cache.get(self.ids),self.vector)

    def test_concurrent_equal_writers_publish_one_complete_entry(self):
        with ThreadPoolExecutor(2) as executor:
            results=list(executor.map(lambda _:self.cache.put(self.ids,self.vector),range(2)))
        self.assertEqual(sum(made for made,_ in results),1)
        np.testing.assert_array_equal(self.cache.get(self.ids),self.vector)
        self.assertEqual(len(list((self.root/'cache').rglob('*.bin'))),1)
        self.assertEqual(list((self.root/'cache').rglob('*.tmp')),[])

    def test_interruption_before_publication_leaves_a_miss_and_allows_retry(self):
        for operation in ('os.fsync', 'publish_new'):
            with self.subTest(operation=operation):
                with patch('medlens.storage.' + operation, side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.cache.put(self.ids, self.vector)
                self.assertIsNone(self.cache.get(self.ids))
                self.assertEqual(list(self.root.rglob('*.tmp')), [])
        self.assertEqual(self.cache.put(self.ids, self.vector), (True, 0.0))
        np.testing.assert_array_equal(self.cache.get(self.ids), self.vector)

    def test_conflicting_writer_cannot_replace_the_winner(self):
        publish = storage.publish_new
        other = np.roll(self.vector, 1)

        def lose_race(temporary, path):
            with patch.object(storage, 'publish_new', publish):
                self.cache.put(self.ids, other)
            publish(temporary, path)

        with patch.object(storage, 'publish_new', lose_race):
            with self.assertRaisesRegex(CacheError, 'Conflicting'):
                self.cache.put(self.ids, self.vector)
        np.testing.assert_array_equal(self.cache.get(self.ids), other)
        self.assertEqual(list(self.root.rglob('*.tmp')), [])

    def test_symlink_prefix_and_invalid_inputs_fail_without_writes(self):
        outside=self.root/'outside';outside.mkdir();key=self.cache.key(self.ids)
        directory_link(self.root/'cache'/key[:2], outside)
        with self.assertRaises(CacheError):self.cache.put(self.ids,self.vector)
        self.assertEqual(list(outside.iterdir()),[])
        for ids in ([101,True,102],[101,40000,102],[1000,102]):
            with self.assertRaises(CacheError):self.cache.get(ids)
