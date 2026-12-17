"""d1 (lfm3-d1) systemone prompt rendering and readout labels.

Mirrors llama.cpp tools/server/server-decision.cpp for choice questions with string state
and instructions (no typed questions).
"""

from __future__ import annotations

D1_HEAD = "<|startoftext|><|im_start|>user\n"
D1_HEADER = "QUESTION:\n"
D1_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"
D1_TAIL = "<think></think>"

# llama.cpp COMMON_DECISION_LFM3_D1_SET_SIZE
SET_SIZE = 16


def _truthy(value) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)) and value == 0:
        return False
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, (list, dict, tuple)):
        return bool(value)
    return True


class D1PromptBuilder:
    def __init__(self, tokenizer, metadata: dict) -> None:
        self.tok = tokenizer
        self.vision_start = int(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
        self.vision_end = int(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
        self.decision_temp = float(metadata.get("lfm3.decision.temperature.choice", 1.0))
        # control tokens (token_type == 3) could be parsed as special tokens if written in user
        # text; d1_break inserts a zero-width space after the first character, like llama.cpp.
        tokens = metadata.get("tokenizer.ggml.tokens") or []
        types = metadata.get("tokenizer.ggml.token_type") or []
        spellings = []
        for text, kind in zip(tokens, types):
            if int(kind) == 3 and len(text) >= 2:
                spellings.append(text)
        spellings.sort(key=len, reverse=True)
        self._spellings = spellings
        self._first = {s[0] for s in spellings}

    def d1_break(self, text: str) -> str:
        if not self._spellings:
            return text
        cur = text
        while True:
            out = []
            i = 0
            changed = False
            while i < len(cur):
                hit = None
                if cur[i] in self._first:
                    for spelling in self._spellings:
                        if cur.startswith(spelling, i):
                            hit = spelling
                            break
                if hit is None:
                    out.append(cur[i])
                    i += 1
                    continue
                out.append(hit[0] + "\u200b" + hit[1:])
                i += len(hit)
                changed = True
            cur = "".join(out)
            if not changed:
                return cur

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def _labels(self, options: list[tuple[str, object]]):
        n = len(options)
        if all(len(k) == 1 and k.isalpha() for k, _ in options):
            codes = [k for k, _ in options]
        elif n <= 26:
            codes = [chr(ord("A") + i) for i in range(n)]
        else:
            codes = [
                chr(ord("A") + i) if i < 26 else chr(ord("A") + (i - 26) // 26) + chr(ord("A") + (i - 26) % 26)
                for i in range(n)
            ]
        groups = []
        for code in codes:
            toks = self.encode(code)
            if len(toks) != 1:
                raise ValueError(f"decision label is not a single token: {code!r}")
            group = [toks[0]]
            space = self.encode(" " + code)
            if len(space) == 1 and space[0] != toks[0]:
                group.append(space[0])
            groups.append(group)
        return codes, groups

    def _choice_block(self, question: dict):
        type_name = question.get("type", "choice")
        if type_name != "choice":
            raise ValueError(f"unsupported question type in d1 server: {type_name!r}")
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError('"criteria" must be a non-empty object')
        options = list(criteria.items())
        codes, groups = self._labels(options)
        instructions = question.get("instructions", "")
        if not isinstance(instructions, str):
            raise ValueError("instructions must be a string")
        lines = []
        for code, (key, desc) in zip(codes, options):
            if _truthy(desc):
                text = desc if isinstance(desc, str) else str(desc)
            else:
                text = key.replace("_", " ")
            lines.append(f"{code} {text}")
        block = (
            self.d1_break(instructions)
            + "\n\nOptions:\n"
            + "\n".join(self.d1_break(line) for line in lines)
            + "\n\nReply with the option code only."
            + D1_ASSISTANT
            + D1_TAIL
        )
        return block, options, groups

    def build(self, state, questions: dict, image_token_counts: list[int] | None = None):
        """Return (token_ids, scopes, readout_positions, groups, options_by_question, image_spans).

        Mirrors llama.cpp fill_task_set: each image is expanded to <|vision_start|> + N embedding
        rows + <|vision_end|> (rows are placeholder token 0 here; image_spans holds their offsets).
        Scopes: head, images and state text are scope 0; each question suffix is scope 1..k.
        """
        if not questions:
            raise ValueError('"questions" must be a non-empty object')
        items = list(questions.items())
        if len(items) > SET_SIZE:
            raise ValueError(f"at most {SET_SIZE} questions per set")
        if not isinstance(state, str):
            state = "" if state is None else str(state)

        prepared = []
        for qid, q in items:
            block, options, groups = self._choice_block(q)
            prepared.append((qid, block, options, groups))

        head_ids = self.encode(D1_HEAD)
        tokens = list(head_ids)
        scopes = [0] * len(head_ids)
        image_spans = []
        for count in image_token_counts or []:
            tokens.append(self.vision_start)
            scopes.append(0)
            image_spans.append((len(tokens), int(count)))
            tokens.extend([0] * int(count))
            scopes.extend([0] * int(count))
            tokens.append(self.vision_end)
            scopes.append(0)

        first_block = prepared[0][1]
        seg0 = self.encode(self.d1_break(state) + "\n\n\nQUESTION:\n" + first_block)
        suffix0 = self.encode(first_block)
        if not seg0 or seg0[-len(suffix0):] != suffix0:
            raise RuntimeError("unexpected tokenization of the decision prompt")
        tokens.extend(seg0)
        scopes.extend([0] * (len(seg0) - len(suffix0)) + [1] * len(suffix0))

        positions = [len(tokens) - 1]
        all_groups = [prepared[0][3]]
        options_by_question = {prepared[0][0]: prepared[0][2]}

        for k, (qid, block, options, groups) in enumerate(prepared[1:], start=2):
            ids = self.encode(D1_HEADER + block)
            tokens.extend(ids)
            scopes.extend([k] * len(ids))
            positions.append(len(tokens) - 1)
            all_groups.append(groups)
            options_by_question[qid] = options
        return tokens, scopes, positions, all_groups, options_by_question, image_spans

    def answer(self, payload_questions: dict, logits_at_positions, options_by_question) -> dict:
        """Turn per-question raw logits [n_questions, vocab] into the systemone answers object."""
        import math

        answers = {}
        for i, (qid, options) in enumerate(options_by_question.items()):
            groups = self._options_groups(payload_questions[qid], options)
            row = logits_at_positions[i]
            scores = [max(float(row[t]) for t in group) for group in groups]
            temp = self.decision_temp
            top = max(scores)
            exps = [math.exp((s - top) / temp) for s in scores]
            total = sum(exps)
            probs = [e / total for e in exps]
            best = max(range(len(probs)), key=lambda j: probs[j])
            answers[qid] = {
                "type": "choice",
                "choice": options[best][0],
                "probabilities": {options[j][0]: probs[j] for j in range(len(options))},
                "confidence": probs[best],
            }
        return answers

    def _options_groups(self, question: dict, options: list[tuple[str, object]]):
        criteria = question.get("criteria") or {}
        ordered = list(criteria.items()) if criteria else options
        _, groups = self._labels(ordered)
        return groups
