from copy import deepcopy
from time import perf_counter
import httpx

class CompressionEvaluator:
    async def compare(self, packet, compression_url='http://localhost:8002', routing_url='http://localhost:8003', dispatch_url='http://localhost:8004'):
        async with httpx.AsyncClient(timeout=600) as client:
            async def post(url, body):
                response = await client.post(url,json=body)
                response.raise_for_status()
                return response.json()
            routed = await post(routing_url+'/v1/route',packet)
            start = perf_counter()
            compressed = await post(compression_url+'/v1/compress/packet',packet)
            overhead = perf_counter()-start
            candidate = compressed['compression_input']
            original = deepcopy(packet)
            for unit in candidate['compression_units']:
                match = next(u for u in original['compression_units'] if u['unit_id']==unit['unit_id'])
                unit_prompt = unit['prompt']
                unit['prompt'] = match['prompt']
                match['compressed_prompt'] = unit_prompt
            expected = deepcopy(original)
            for u in expected['compression_units']:
                del u['compressed_prompt']
            if candidate != expected:
                raise ValueError('Compression changed group metadata')
            compressed_routed = deepcopy(routed)
            for u in compressed_routed['compression_units']:
                u['prompt'] = next(x['compressed_prompt'] for x in original['compression_units'] if x['unit_id']==u['unit_id'])
            # Parallel within each arm; sequential arms avoid doubling rate pressure.
            before = await post(dispatch_url+'/v1/dispatch',routed)
            after = await post(dispatch_url+'/v1/dispatch',compressed_routed)
            return {'without_sdtc':before,'with_sdtc':after,'compression_seconds':overhead,'compression_metrics':compressed['metrics'],'optimized_packet':packet,'compressed_packet':compressed_routed,'quality_review':'Compare correctness and constraints manually; similarity is not correctness.'}
