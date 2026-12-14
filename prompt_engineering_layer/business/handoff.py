"""The SDTC boundary: one executable instruction per connected task group."""
class CompressionHandoff:
    def build(self, groups, unified=False):
        units = []
        for group in groups:
            # Jobs are planning metadata, never independently dispatched.
            unit = {k: v for k, v in group.items() if k != 'jobs'}
            if unified:
                unit['prompt'] = group['jobs'][0]['plan']['unified_prompt']
                if len(group['jobs']) == 1 and group.get('original_instruction') == group['prompt']:
                    unit['prompt'] = group['prompt']
            elif len(group['jobs']) > 1:
                unit['prompt'] = 'Complete the following deliverables together in one response, respecting their stated dependencies:\n\n' + group['prompt']
            unit['unit_id'] = group['group_id']
            unit['atomic'] = True
            unit['dependencies'] = {j['job_id']: j['depends_on'] for j in group['jobs']}
            units.append(unit)
        return units
