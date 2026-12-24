"""Minimal OpenAI-compatible chat client (stdlib only) for llama-server / vLLM / Ollama, with images and robust
JSON / code-block extraction. Every call is appended to a JSONL trace so runs can be audited and replayed."""
import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class LLMError(RuntimeError):
    pass


def image_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    mime = 'image/png' if str(path).endswith('.png') else 'image/jpeg'
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}


def user_message(text, images=()):
    """A user turn; images = [(caption, path)] interleaved as caption text then the image."""
    if not images:
        return {'role': 'user', 'content': text}
    parts = [{'type': 'text', 'text': text}]
    for caption, p in images:
        parts.append({'type': 'text', 'text': caption})
        parts.append(image_part(p))
    return {'role': 'user', 'content': parts}


_THINK = re.compile(r'<(think|thought|thinking)>.*?</\1>', re.S | re.I)


def strip_thinking(text):
    text = _THINK.sub('', text)
    # Gemma-style channel markers, if a template leaks them
    return re.sub(r'<\|?channel\|?>.*?<\|?message\|?>', '', text, flags=re.S).strip()


def extract_json(text):
    """The first JSON object in text (fenced ```json block preferred). Raises ValueError."""
    text = strip_thinking(text)
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S)
    if m:
        return json.loads(m.group(1))
    start = text.find('{')
    while start != -1:
        depth, in_str, esc = 0, False, False
        for k in range(start, len(text)):
            c = text[k]
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:k + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find('{', start + 1)
    raise ValueError('no JSON object in the answer')


def extract_python(text):
    """The longest ```python fenced block in text. Raises ValueError."""
    text = strip_thinking(text)
    blocks = re.findall(r'```(?:python|py)\s*\n(.*?)```', text, re.S)
    if not blocks:
        blocks = re.findall(r'```\s*\n(.*?)```', text, re.S)
    if not blocks:
        raise ValueError('no ```python code block in the answer')
    return max(blocks, key=len).strip() + '\n'


class ChatLLM:
    def __init__(self, url, model, timeout=900.0, trace_path=None):
        self.url, self.model, self.timeout = url, model, timeout
        self.trace_path = Path(trace_path) if trace_path else None
        self.calls = 0
        self.last_finish = None

    def _trace(self, rec):
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')

    def chat(self, messages, temperature=0.2, max_tokens=4096, tag='', thinking=False):
        body = {'model': self.model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens,
                'chat_template_kwargs': {'enable_thinking': bool(thinking)}}
        body.update(getattr(self, 'extra', None) or {})     # cfg.llm_extra (set by the orchestrator)
        if getattr(self, 'loop_guard', False):
            return self._chat_stream(body, messages, tag)
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                resp = json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors='replace')[:500]
            raise LLMError(f'LLM request to {self.url} failed: {e} {body}') from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f'LLM request to {self.url} failed: {e}') from e
        self.last_finish = resp['choices'][0].get('finish_reason')
        msg = resp['choices'][0]['message']
        text = msg.get('content') or ''
        self.calls += 1
        self._trace({'tag': tag, 'finish': self.last_finish, 'time_s': round(time.time() - t0, 2), 'usage': resp.get('usage'),
                     'messages': _redact_images(messages), 'reasoning': msg.get('reasoning_content'), 'answer': text})
        return text

    def _base_url(self):
        return self.url.split('/v1/')[0]

    def _post(self, route, body):
        req = urllib.request.Request(self._base_url() + route, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def _count_tokens(self, messages, text, thinking):
        """Exact server-side counts for a stream that was cut off (no usage chunk): the chat template applied to the
        prompt, and the generated text, tokenized by the same server (as the ChatScene adapter budgets)."""
        tpl = self._post('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': bool(thinking)}})
        prompt = len(self._post('/tokenize', {'content': tpl['prompt'], 'add_special': True})['tokens'])
        completion = len(self._post('/tokenize', {'content': text, 'add_special': False})['tokens'])
        return {'prompt_tokens': prompt, 'completion_tokens': completion, 'total_tokens': prompt + completion,
                'estimated_by': 'tokenize (stream aborted on a repetition loop)'}

    def _chat_stream(self, body, messages, tag):
        """cfg.loop_guard: stream the answer and stop it as soon as it loops (finish = 'loop')."""
        body = dict(body, stream=True, stream_options={'include_usage': True})
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        t0, text, reasoning, finish, usage, n = time.time(), '', '', None, None, 0
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                for raw in r:
                    line = raw.decode(errors='replace').strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        break
                    ev = json.loads(data)
                    if ev.get('usage'):
                        usage = ev['usage']
                    for ch in ev.get('choices') or []:
                        d = ch.get('delta') or {}
                        text += d.get('content') or ''
                        reasoning += d.get('reasoning_content') or ''
                        finish = ch.get('finish_reason') or finish
                    n += 1
                    if n % 16 == 0 and looping(text):
                        finish = 'loop'
                        break
        except urllib.error.HTTPError as e:
            raise LLMError(f'LLM request to {self.url} failed: {e} {e.read().decode(errors="replace")[:500]}') from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f'LLM request to {self.url} failed: {e}') from e
        if finish == 'loop' or not usage:
            usage = self._count_tokens(messages, (reasoning + text) if reasoning else text, body.get(
                'chat_template_kwargs', {}).get('enable_thinking'))
        self.last_finish = finish
        self.calls += 1
        self._trace({'tag': tag, 'finish': finish, 'time_s': round(time.time() - t0, 2), 'usage': usage,
                     'messages': _redact_images(messages), 'reasoning': reasoning or None, 'answer': text})
        return text


def looping(text, min_repeats=8, max_period=4):
    """True when the last non-blank lines are one block of 1-4 lines repeated >= min_repeats times in a row
    (held-out set A, car_on_sidewalk: '# Let's use a small step.' / '# We'll use a small step.' to the token limit)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for p in range(1, max_period + 1):
        n = p * min_repeats
        if len(lines) < n:
            break
        tail = lines[-n:]
        if all(tail[k] == tail[k % p] for k in range(n)) and len(set(tail[:p])) == p or (
                p == 1 and len(set(tail)) == 1):
            return True
    return False


def _redact_images(messages):
    out = []
    for m in messages:
        c = m['content']
        if isinstance(c, list):
            c = [p if p.get('type') != 'image_url' else {'type': 'image_url', 'image_url': '<image>'} for p in c]
        out.append({'role': m['role'], 'content': c})
    return out


class ScriptedLLM:
    """Offline stand-in for tests: returns canned answers keyed by the call tag (a list = answers in order)."""

    def __init__(self, answers, trace_path=None):
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in answers.items()}
        self.trace_path, self.calls, self.log = trace_path, 0, []

    def chat(self, messages, temperature=0.2, max_tokens=4096, tag='', thinking=False):
        key = tag.split(':')[0]
        q = self.answers.get(key)
        if not q:
            raise LLMError(f'ScriptedLLM has no answer for tag {tag!r}')
        self.calls += 1
        self.log.append((tag, messages))
        return q.pop(0) if len(q) > 1 else q[0]


def ask_json(llm, messages, cfg_agent, tag, retries=2, validate=None, salvage=None):
    """Chat until the answer parses as JSON (and passes validate(obj) -> error str or None).
    salvage(text) -> obj | None is tried on an unusable answer before asking again (at temperature 0 the model
    usually repeats the same malformed answer)."""
    msgs = list(messages)
    last = ''
    for attempt in range(retries + 1):
        text = llm.chat(msgs, cfg_agent.temperature, cfg_agent.max_tokens, tag=f'{tag}:{attempt}',
                        thinking=cfg_agent.thinking)
        try:
            obj = extract_json(text)
            err = validate(obj) if validate else None
            if not err:
                return obj
        except (ValueError, json.JSONDecodeError) as e:
            err = str(e)
        if salvage:
            obj = salvage(text)
            if obj is not None and not (validate(obj) if validate else None):
                return obj
        last = err
        msgs = msgs + [{'role': 'assistant', 'content': text},
                       {'role': 'user', 'content': f'That answer was not usable: {err}. Reply again with only the '
                                                   f'JSON object, following the schema exactly.'}]
    raise LLMError(f'{tag}: no valid JSON after {retries + 1} tries ({last})')
