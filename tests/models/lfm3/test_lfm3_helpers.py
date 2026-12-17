from freetoken.models.lfm3.prompt import D1PromptBuilder
from freetoken.models.lfm3.vision import FACTOR, smart_resize


def test_smart_resize_rounds_to_factor():
    assert FACTOR == 32
    assert smart_resize(480, 270, 65536, 2166784) == (480, 256)
    # half-even rounding: 720 / 32 = 22.5 -> 22 -> 704
    assert smart_resize(1280, 720, 65536, 2166784)[1] == 704


def test_smart_resize_respects_pixel_budget():
    tw, th = smart_resize(4000, 3000, 65536, 2166784)
    assert tw % FACTOR == 0 and th % FACTOR == 0
    assert tw * th <= 2166784
    tw, th = smart_resize(100, 50, 65536, 2166784)
    assert tw * th >= 65536


class _StubTokenizer:
    specials = {
        "<|startoftext|>": 124894,
        "<|im_start|>": 124899,
        "<|im_end|>": 124900,
        "<|vision_start|>": 125009,
        "<|vision_end|>": 125010,
        "<think>": 124901,
        "</think>": 124902,
    }

    def convert_tokens_to_ids(self, token):
        return self.specials[token]

    def encode(self, text, add_special_tokens=False):
        out = []
        i = 0
        keys = sorted(self.specials, key=len, reverse=True)
        while i < len(text):
            for key in keys:
                if text.startswith(key, i):
                    out.append(self.specials[key])
                    i += len(key)
                    break
            else:
                out.append(1000 + ord(text[i]))
                i += 1
        return out


def test_prompt_builds_scoped_questions_and_image_spans():
    tok = _StubTokenizer()
    meta = {"lfm3.decision.temperature.choice": 1.25}
    builder = D1PromptBuilder(tok, meta)
    questions = {
        "a": {
            "type": "choice",
            "instructions": "first?",
            "criteria": {"yes": "it is", "no": "it is not"},
        },
        "b": {
            "type": "choice",
            "instructions": "second?",
            "criteria": {"yes": "it is", "no": "it is not"},
        },
    }
    tokens, scopes, positions, groups, opts, spans = builder.build("state", questions, [2, 3])
    assert spans == [(len(builder.encode("<|startoftext|><|im_start|>user\n")) + 1, 2), (len(builder.encode("<|startoftext|><|im_start|>user\n")) + 5, 3)]
    assert scopes[spans[0][0] - 1] == 0
    assert sorted(set(scopes)) == [0, 1, 2]
    assert positions[0] < positions[1]
    assert [g for g in groups] == [[[1000 + ord("A")], [1000 + ord("B")]], [[1000 + ord("A")], [1000 + ord("B")]]]
    assert list(opts) == ["a", "b"]
    assert tokens[spans[0][0]] == 0 and tokens[spans[0][0] + 2] == 125010
