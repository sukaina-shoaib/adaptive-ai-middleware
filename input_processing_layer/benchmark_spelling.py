"""Measure real local spelling latency and exact sentence accuracy."""
import statistics
from time import perf_counter
from business_layer.spell_corrector import SpellCorrector

cases = [('hey how are yo','hey how are you'), ('hey hw are you','hey how are you'), ('I am wearing a soc','I am wearing a sock'), ('Connect the client using a soc','Connect the client using a socket'), ('genrate a class digram','generate a class diagram'), ('Explain AST and ADT','Explain AST and ADT'), ('Explain cloud computing','Explain cloud computing'), ('heyy hw are yu','hey how are you')]
cases.extend([
    ('heyy hwo are yu', 'hey how are you'),
    ('i am making ml modl and detecting the output type tll me wht to do',
     'i am making ml model and detecting the output type tell me what to do'),
    ('Explain FastAPI and Qwen', 'Explain FastAPI and Qwen'),
])
start = perf_counter()
corrector = SpellCorrector()
print(f'Startup: {(perf_counter()-start)*1000:.2f} ms; contextual: {corrector.scorer is not None}')
for phase in ('first','repeat'):
    times = []
    correct = 0
    for prompt, expected in cases:
        start = perf_counter()
        result, _ = corrector.correct(prompt)
        ms = (perf_counter()-start)*1000
        times.append(ms)
        correct += result == expected
        print(f'{ms:8.2f} ms | {result == expected} | {result}')
    print(f'{phase}: {correct}/{len(cases)} exact matches; median {statistics.median(times):.2f} ms; max {max(times):.2f} ms')
