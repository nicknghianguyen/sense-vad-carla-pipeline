"""Budgeted adapter for the public ChatScene dynamic retrieval pipeline.

Uses upstream prompts, database, dot-product top-k retrieval and assembly.
Changes only LLM transport (local Gemma), embedding device and output paths.
Does not invent missing snippets, repair code, or claim simulation success.
Run with a Python environment containing sentence_transformers and torch.
"""
import argparse
import hashlib
import io
import json
import pickle
import re
import subprocess
import time
import urllib.request
from pathlib import Path


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('Database must contain only plain data')


def post(base, route, body, timeout=180):
    request = urllib.request.Request(base + route, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class BudgetedLLM:
    def __init__(self, base, model, out, reference):
        self.base, self.model, self.out = base, model, out
        rows = [json.loads(line) for line in (reference / 'llm_trace.jsonl').read_text().splitlines()]
        self.limits = {key: sum(row['usage'][key] for row in rows)
                       for key in ('prompt_tokens', 'completion_tokens')}
        self.limits['calls'] = len(rows)
        self.used = dict.fromkeys(self.limits, 0)

    def generate(self, messages, tag, max_tokens=4096):
        template = post(self.base, '/apply-template', {
            'messages': messages, 'chat_template_kwargs': {'enable_thinking': False}})
        tokens = post(self.base, '/tokenize', {'content': template['prompt'], 'add_special': True})
        # Small conservative allowance for server-side template bookkeeping.
        prompt_n = len(tokens['tokens']) + 16
        if self.used['calls'] >= self.limits['calls']:
            raise RuntimeError('LLM call budget exhausted')
        if (self.limits['prompt_tokens'] is not None and
                self.used['prompt_tokens'] + prompt_n > self.limits['prompt_tokens']):
            raise RuntimeError('Input-token budget exhausted')
        max_tokens = min(max_tokens, self.limits['completion_tokens'] - self.used['completion_tokens'])
        if max_tokens <= 0:
            raise RuntimeError('Output-token budget exhausted')
        self.used['calls'] += 1
        start = time.monotonic()
        response = post(self.base, '/v1/chat/completions', {
            'model': self.model, 'messages': messages, 'temperature': 0,
            'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': False}})
        usage = response['usage']
        for key in ('prompt_tokens', 'completion_tokens'):
            self.used[key] += usage[key]
        choice = response['choices'][0]
        record = {'tag': tag, 'messages': messages, 'answer': choice['message']['content'],
                  'finish': choice['finish_reason'], 'usage': usage,
                  'time_s': round(time.monotonic() - start, 3)}
        with (self.out / 'llm_trace.jsonl').open('a') as file:
            file.write(json.dumps(record) + '\n')
        if any(self.limits[key] is not None and self.used[key] > self.limits[key] for key in self.used):
            raise RuntimeError('Server usage exceeded preflight budget; result is not budget matched')
        if choice['finish_reason'] != 'stop':
            raise RuntimeError('Truncated LLM response')
        return record['answer']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('runs/jaywalk_0912_r9_fewshot'))
    parser.add_argument('--spec', type=Path, default=Path('agentic/specs/jaywalking_cctv.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8093')
    parser.add_argument('--model', default='gemma-4-12b-it-Q4_K_M')
    parser.add_argument('--cache', default='/tmp/chatscene-model-cache')
    parser.add_argument('--use-llm', action='store_true')
    parser.add_argument('--description-file', type=Path, help='Explicit prose paraphrase; saved verbatim for auditing')
    parser.add_argument('--budget-json', type=Path, help='Optional explicit calls/prompt_tokens/completion_tokens ceilings; null input ceiling means report only')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    upstream = args.upstream.resolve()
    raw = (upstream / 'retrieve/database_v1.pkl').read_bytes()
    database = DataOnlyUnpickler(io.BytesIO(raw)).load()
    spec = json.loads(args.spec.read_text())
    # The original request is preserved, including requirements outside ChatScene's schema.
    description = (spec['title'] + '. Anomaly requirements: ' + ' '.join(spec['anomaly_rules'])
                   + ' Nominal twin requirements: ' + ' '.join(spec['nominal_rules'])
                   + ' Camera: ' + spec['camera'] + '. Constraints: ' + json.dumps(spec['constraints']))
    if args.description_file:
        description = args.description_file.read_text().strip()
    (args.out / 'input.txt').write_text(description)
    llm = BudgetedLLM(args.url, args.model, args.out, args.reference)
    if args.budget_json:
        llm.limits = json.loads(args.budget_json.read_text())
    meta = {'upstream_commit': subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip(),
            'database_sha256': hashlib.sha256(raw).hexdigest(), 'spec': spec,
            'model': args.model, 'encoder': 'sentence-transformers/sentence-t5-large',
            'embedding_device': 'cpu', 'use_llm': args.use_llm,
            'limits': llm.limits, 'renders': 0, 'simulation_success': None}
    (args.out / 'metadata.json').write_text(json.dumps(meta, indent=2))
    started = time.monotonic()
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(8)
        encoder = SentenceTransformer(meta['encoder'], device='cpu', cache_folder=args.cache).float()
        meta['embedding_dtype'] = str(next(encoder.parameters()).dtype)
        print('Encoder loaded; building database embeddings', flush=True)
        embeddings = {key: encoder.encode(value['description'], convert_to_tensor=True, show_progress_bar=False)
                      for key, value in database.items()}
        meta['encoder_prepare_s'] = round(time.monotonic() - started, 3)
        print('Database embeddings ready', flush=True)
        active = time.monotonic()
        prompt = (upstream / 'retrieve/prompts/extraction.txt').read_text().format(scenario=description)
        answer = llm.generate([{'role': 'system', 'content': 'You are a helpful assistant.'},
                               {'role': 'user', 'content': prompt}], 'extract')
        match = re.search(r'Adversarial Object:(.*?)Behavior:(.*?)Geometry:(.*?)Spawn Position:(.*)', answer, re.DOTALL)
        if not match:
            raise ValueError('Upstream extraction regex did not match')
        obj, behavior, geometry, spawn = [s.strip() for s in match.groups()]
        (args.out / 'extraction.json').write_text(json.dumps(dict(zip(
            ['object', 'behavior', 'geometry', 'spawn'], [obj, behavior, geometry, spawn])), indent=2))
        retrieved, snippets = {}, {}
        for key, query in zip(('behavior', 'geometry', 'spawn'), (behavior, geometry, spawn)):
            query_embedding = encoder.encode([query], convert_to_tensor=True, show_progress_bar=False)
            scores = (query_embedding @ embeddings[key].T).squeeze(0)
            indices = scores.topk(k=3).indices.tolist()
            retrieved[key] = [{'index': i, 'score': float(scores[i]),
                               'description': database[key]['description'][i],
                               'snippet': database[key]['snippet'][i]} for i in indices]
            snippets[key] = retrieved[key][0]['snippet']
        (args.out / 'retrieval.json').write_text(json.dumps(retrieved, indent=2))
        if args.use_llm:
            system = ('Your goal is to assist me in writing snippets using Scenic 2.1 for CARLA simulation. '
                      'Scenic is a domain-specific probabilistic programming language designed for modeling '
                      'environments in cyber-physical systems like robots and autonomous vehicles. Please adhere '
                      'strictly to the Scenic 2.1 API, avoiding the use of any non-existent APIs or the Python random package.')
            for key, query in zip(('behavior', 'geometry', 'spawn'), (behavior, geometry, spawn)):
                examples = '\n' + ''.join('Description: ' + r['description'] + '\nSnippet:\n```scenic\n'
                                           + r['snippet'] + '```\n' for r in retrieved[key])
                prompt = (upstream / ('retrieve/prompts/' + key + '.txt')).read_text().format(
                    content=examples, current_description=query)
                answer = llm.generate([{'role': 'system', 'content': system},
                                       {'role': 'user', 'content': prompt}], key)
                matches = re.findall(r'```scenic(.*?)```', answer, re.DOTALL)
                if not matches:
                    raise ValueError('No Scenic fenced block in ' + key)
                snippets[key] = matches[0].strip()
        town, geometry_code = snippets['geometry'].split('\n', 1)
        # Absolute map path is the only change to upstream code assembly.
        maps = upstream / 'safebench/scenario/scenario_data/scenic_data/maps'
        head = ("param map = localPath(f'" + str(maps) + "/{Town}.xodr')\n"
                "param carla_map = Town\nmodel scenic.simulators.carla.model\n"
                'EGO_MODEL = "vehicle.lincoln.mkz_2017"\n')
        code = '\n'.join([repr(description), town, head, snippets['behavior'], geometry_code,
                          snippets['spawn'].format(AdvObject=obj)])
        (args.out / 'scenario.scenic').write_text(code)
        meta['status'] = 'assembled_not_simulated'
        meta['generation_s'] = round(time.monotonic() - active, 3)
    except Exception as exc:
        meta['status'] = 'error'
        meta['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        meta['usage'] = llm.used
        meta['wall_s'] = round(time.monotonic() - started, 3)
        (args.out / 'metadata.json').write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
