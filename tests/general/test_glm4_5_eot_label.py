# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.template import get_template


def _make_glm_tokenizer():
    # A byte-level GLM tokenizer keeps this regression independent of model downloads
    # while exercising the `<|user|>` turn terminator splice.
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token='<|endoftext|>',
        pad_token='<|endoftext|>',
        additional_special_tokens=[
            '[gMASK]', '<sop>', '<|system|>', '<|user|>', '<|assistant|>', '<|observation|>', '<think>', '</think>'
        ])
    tokenizer.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False)
    return tokenizer


class TestGLM4_5EndOfTurnLabel(unittest.TestCase):
    """GLM-4.5/4.6 (`glm4_5`) must keep the turn-terminating `<|user|>` token in labels.

    The model stops generating on `<|user|>` (see the shipped generation_config.json
    stop tokens), so without it in the supervised tokens the model is never taught to
    stop. See issue #10875.
    """

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _make_glm_tokenizer()

    def _supervised_text(self, messages, template_type='glm4_5'):
        template = get_template(self.tokenizer, template_type=template_type)
        template.set_mode('train')
        encoded = template.encode({'messages': messages})
        return self.tokenizer.decode([t for t in encoded['labels'] if t != -100])

    def test_single_turn_trains_turn_terminator(self):
        supervised = self._supervised_text([
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': 'hello'
            },
        ])
        self.assertTrue(supervised.endswith('hello<|user|>'), supervised)

    def test_every_answer_trains_turn_terminator(self):
        supervised = self._supervised_text([
            {
                'role': 'user',
                'content': 'hi'
            },
            {
                'role': 'assistant',
                'content': 'hello'
            },
            {
                'role': 'user',
                'content': 'again'
            },
            {
                'role': 'assistant',
                'content': 'world'
            },
        ])
        self.assertEqual(supervised.count('<|user|>'), 2, supervised)
        self.assertTrue(supervised.endswith('world<|user|>'), supervised)


if __name__ == '__main__':
    unittest.main()
