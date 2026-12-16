"""AST/ADT business layer with selective MiniLM/DeBERTa candidate assistance."""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from functools import cached_property
from hashlib import sha256
from uuid import uuid4
from pathlib import PurePosixPath
import io
import mimetypes
import gzip
import json
import os
import base64
import zipfile
from time import perf_counter
from threading import RLock

_JOB_LOCK=RLock()
from .phrase_factoring import factor_phrases, decode_phrases
from .layout_factoring import normalize_layout

from .codec import ADTCodec, Compression
from .transport import encode_transport
from .assets import Asset, collect_assets
from .source_tree import IMAGE_EXTENSIONS
from .audio_delta import AUDIO_EXTENSIONS, AudioResult, DeltaEncoder
from .markdown import DocumentToMarkdown, MarkdownResult
from .markdown_ast import MarkdownAST
from .ast_optimizer import optimize_generated_image_nodes
from .readable_optimizer import optimize_model_markdown
from .model_reference import make_shared_text
from .neural_factoring import factor_semantic_pages

@dataclass
class Job:
    id:str
    filename:str
    source:bytes
    markdown:MarkdownResult
    compressed:Compression
    media_assets:list[Asset]
    original_markdown:str
    asset_aliases:dict[str,str]
    ocr_requested:bool=False
    stage_seconds:dict=field(default_factory=dict)

    profile:str='full'
    ocr_workers:int=1
    ocr_tasks:int=0
    ocr_cache_hits:int=0
    audio_result:AudioResult|None=None
    prompt_mode:bool=False

    def _original_markdown_restored(self) -> bool:
        return self._original_markdown_restored_cached

    @cached_property
    def _original_markdown_restored_cached(self) -> bool:
        from .path_optimizer import image_link_sources, restore_image_links
        try:
            decoded = ADTCodec.decode(self.compressed.compact)
            if decoded != self.markdown.markdown:
                return False
            sources = image_link_sources(self.original_markdown)
            restored = restore_image_links(decoded, sources, self.asset_aliases)
            return restored == self.original_markdown
        except (ValueError, IndexError, TypeError):
            return False

    @cached_property
    def _optimized_readable_cached(self):
        """Optional second mode: compact model-readable Markdown."""
        if self.profile == 'fast':
            from .readable_optimizer import ReadableResult
            source = self.markdown.markdown
            counter = self._counter()
            image, _ = optimize_generated_image_nodes(source)
            candidates = [source, image, normalize_layout(source,counter), normalize_layout(image,counter)]
            best = min(candidates,key=lambda t:(counter.count(t),len(t.encode())))
            return ReadableResult(best,'fast_layout_ast' if best!=source else 'original_markdown',
                                  counter.count(source),counter.count(best),counter.exact,counter.name,len(candidates))
        return optimize_model_markdown(self.markdown.markdown, self._counter())

    def optimized_readable_result(self):
        return self._optimized_readable_cached

    def optimized_readable(self)->str:
        return self.optimized_readable_result().text

    def _trusted_ocr(self):
        readings = [n.metadata.get('ocr_confidence_median') for n in self.markdown.tree.ordered_nodes() if n.kind == 'ocr_unverified']
        return bool(readings) and all(isinstance(v, (int, float)) and v >= 90 for v in readings)

    @cached_property
    def model_ready_selection(self):
        """Select the smallest complete readable candidate, including reference cost.

        Canonical converted Markdown stays available for strict preservation.
        Reference factoring starts from the canonical AST, never a previously
        flattened page index. Neural comparison runs only on eligible blocks.
        """
        from pathlib import Path
        from .path_optimizer import image_link_sources
        counter = self._counter()
        source = self.markdown.markdown
        suffix = Path(self.filename).suffix.lower()
        if self.prompt_mode:
            # Dedicated readable prompt route; never emit glossary references.
            # Canonical AST/ADT transport remains unchanged.
            from .prompt_ast import factor_prompt, reduce_subtrees
            started=perf_counter()
            normalized=normalize_layout(source,counter)
            neural=factor_prompt(source,counter=counter)
            if not neural.groups and neural.status in {"prompt_no_similarity_candidates", "prompt_no_comparable_instruction_nodes", "prompt_no_validated_net_reduction"}:
                subtree=reduce_subtrees(source,counter=counter)
                if subtree.groups:
                    neural=subtree
                else:
                    neural.rejection_counts.update({"subtree_"+k:v for k,v in subtree.rejection_counts.items()})
                    neural.rejection_counts["subtree_status:"+subtree.status]=1
            candidate=normalize_layout(neural.text,counter)
            valid=(image_link_sources(candidate)==image_link_sources(source)
                   and counter.count(candidate)<counter.count(normalized)
                   and neural.groups>0)
            selected=('neural_ast_adt_prompt_pruning',candidate) if valid else (
                ('prompt_layout_ast',normalized) if normalized!=source else ('safe',source))
            self._neural_result=neural
            self._neural_status=neural.status
            self._neural_groups=neural.semantic_groups
            self._neural_pairs_checked=neural.pairs_checked
            self._phrase_results={}
            self._phrase_eligible_spans=0
            self._selected_phrase=None
            self._code_tokens_saved=0
            self._neural_net_tokens_saved=max(0,counter.count(normalized)-counter.count(selected[1]))
            self._routed_adt_tokens_saved=self._neural_net_tokens_saved
            self.stage_seconds['neural_ast_layout']=round(perf_counter()-started,3)
            self.stage_seconds['phrase_factoring']=0.0
            return selected
        options = [('safe', source)]
        if suffix in {'.pdf', '.pptx', '.docx'}:
            plain, _ = optimize_generated_image_nodes(source)
            options.append(('image_ast', plain))
        self._neural_status = 'not_applicable_for_file_type'
        neural_start = perf_counter()
        if suffix in {'.pdf', '.pptx', '.docx', '.markdown', '.md', '.txt'} | IMAGE_EXTENSIONS:
            # User-authored prompts may use repetition for emphasis. Keep all
            # occurrence positions, and do not semantically merge their wording.
            # Exact AST/Map factors can still save text tokens on repeated blocks.
            neural = factor_semantic_pages(source, counter=counter,
                                           allow_semantic=(suffix not in ({'.md', '.markdown', '.txt'} | IMAGE_EXTENSIONS) or
                                               (suffix in IMAGE_EXTENSIONS and self._trusted_ocr())),
                                           include_ocr=suffix in IMAGE_EXTENSIONS or suffix in {'.pdf', '.docx', '.pptx'},
                                           allow_line_factors=suffix not in {'.md', '.markdown', '.txt'},
                                           **({'max_nodes':384,'max_comparisons':48} if self.profile=='fast' else {}))
            if suffix in (IMAGE_EXTENSIONS | {'.pdf', '.docx', '.pptx'}) and self._trusted_ocr():
                contextual = factor_semantic_pages(source, counter=counter, include_ocr=True,
                    ocr_paragraphs=True, allow_semantic=True, max_nodes=384, max_comparisons=48)
                if counter.count(contextual.text) < counter.count(neural.text):
                    neural = contextual
            if suffix in (IMAGE_EXTENSIONS | {'.pdf', '.docx', '.pptx'}) and self._trusted_ocr() and not neural.groups:
                from .prompt_ast import reduce_subtrees
                subtree=reduce_subtrees(source,counter=counter,include_ocr=True)
                if subtree.groups:
                    neural=subtree
            self._neural_result = neural
            self._neural_status = neural.status
            self._neural_groups = neural.semantic_groups
            self._neural_pairs_checked = neural.pairs_checked
            if neural.groups:
                method = 'neural_ast_adt' if neural.semantic_groups else 'exact_ast_adt'
                options.append((method, neural.text))
                if suffix in {'.pdf', '.pptx', '.docx'}:
                    candidate, _ = optimize_generated_image_nodes(neural.text)
                    options.append((method + '_image_ast', candidate))
        expected = image_link_sources(source)
        valid = [(name, value) for name, value in options
                 if image_link_sources(value) == expected]
        # Compare the best exact/non-neural route and neural route independently.
        # Phrase factoring can outperform whole-block factoring, so keep the
        # original AST text (with safe image cleanup) as an alternative.
        phrase_allowed = suffix in {'.pdf', '.pptx', '.docx', '.markdown', '.md', '.txt',
                                    '.csv', '.xlsx', '.png', '.jpg', '.jpeg', '.webp',
                                    '.bmp', '.tiff', '.tif', '.gif'} | IMAGE_EXTENSIONS
        from functools import lru_cache
        @lru_cache(maxsize=32)
        def text_cost(value):
            return (counter.count(value), len(value.encode('utf-8')))
        cost = lambda option: text_cost(option[1])
        if hasattr(self, '_neural_result') and self._neural_result.semantic_groups:
            exact = factor_semantic_pages(source, counter=counter, exact_only=True,
                                          allow_semantic=False, allow_line_factors=True)
            if exact.groups:
                self._exact_result = exact
                valid.append(('exact_ast_adt', exact.text))
                if suffix in {'.pdf', '.pptx', '.docx'}:
                    exact_clean, _ = optimize_generated_image_nodes(exact.text)
                    valid.append(('exact_ast_adt_image_ast', exact_clean))
        if phrase_allowed:
            for name, seed in list(valid):
                normalized = normalize_layout(seed, counter)
                if normalized != seed and image_link_sources(normalized) == expected:
                    valid.append((name+'_layout_ast', normalized))
        self.stage_seconds['neural_ast_layout'] = round(perf_counter()-neural_start,3)
        self._phrase_results = {}
        self._phrase_eligible_spans = 0
        start = perf_counter()
        if phrase_allowed:
            seeds = []
            for condition in (
                    lambda n: 'ast_adt' not in n,
                    lambda n: n.startswith('exact_ast_adt'),
                    lambda n: n.startswith('neural_ast_adt')):
                pool = [v for v in valid if condition(v[0]) and not v[0].endswith('_phrase_adt')]
                if pool:
                    seed = min(pool, key=cost)
                    if seed[1] not in [x[1] for x in seeds]:
                        seeds.append(seed)
            for name, seed in seeds:
                result = factor_phrases(seed, counter,
                    **({'max_groups':min(400,max(240,counter.count(seed)//90))} if self.profile=='fast' else {}))
                self._phrase_eligible_spans = max(self._phrase_eligible_spans, result.eligible_spans)
                if result.groups and image_link_sources(result.text) == expected:
                    method = name + '_phrase_adt'
                    self._phrase_results[method] = result
                    valid.append((method, result.text))
        self.stage_seconds['phrase_factoring'] = round(perf_counter()-start, 3)
        self._code_tokens_saved = 0
        if self.profile=='fast' and suffix in {'.py','.pyw','.pyi','.ipynb'}:
            from .code_factoring import compact_python_markdown
            candidate = compact_python_markdown(source,counter)
            if counter.count(candidate)<counter.count(source):
                valid.append(('python_ast_whitespace',candidate))
                self._code_tokens_saved = counter.count(source)-counter.count(candidate)
        selected = min(valid, key=cost)
        self._selected_phrase = self._phrase_results.get(selected[0])
        # Measure total incremental neural saving against the best exact route,
        # not against an intermediate or an unselected candidate.
        best_non_neural = min((v for v in valid if not v[0].startswith('neural_ast_adt')), key=cost)
        self._neural_net_tokens_saved = max(0, cost(best_non_neural)[0] - cost(selected)[0])
        self._routed_adt_tokens_saved = max(0, min(cost(v)[0] for v in valid
            if 'ast_adt' not in v[0] and 'phrase_adt' not in v[0]) - cost(selected)[0])
        return selected

    def model_ready(self)->str:
        """Actual default model input, also used for routing and ZIP export."""
        return self.model_ready_selection[1]

    def experimental_reference_result(self):
        return self._reference_cached

    @cached_property
    def _reference_cached(self):
        """Optional human-readable dictionary format; never default model input."""
        from pathlib import Path
        from .source_tree import CODE_EXTENSIONS, NOTEBOOK_EXTENSIONS, XML_EXTENSIONS
        safe_text = self.model_ready()
        # Refuse shared-reference rewrites for source-code files even without
        # Markdown fences. This includes code with strings and comment syntax.
        if Path(self.filename).suffix.lower() in (CODE_EXTENSIONS | NOTEBOOK_EXTENSIONS | XML_EXTENSIONS):
            from .model_reference import SharedTextResult
            n = self._counter().count(safe_text)
            return SharedTextResult(safe_text, 'safe_fallback', n, n, True, 0,
                                    'source-code file: preserve complete readable code')
        return make_shared_text(self.compressed, self.compressed.baseline, self._counter())

    def experimental_reference_text(self) -> str:
        return self.experimental_reference_result().text

    def handoff_audit(self) -> dict:
        return dict(self._handoff_cached)

    @cached_property
    def _handoff_cached(self) -> dict:
        """Report objectively checkable preservation claims, not inferred meaning.

        Full original bytes and exact reconstructed Markdown are different forms
        of preservation. An AI answer-equivalence claim needs external testing.
        """
        from .path_optimizer import image_link_sources
        from .model_reference import decode_shared_text
        original_links = image_link_sources(self.original_markdown)
        ready_links = image_link_sources(self.model_ready())
        # Both variants refer to the same ordered image occurrences, even if
        # their alt text or original path length differs.
        missing_assets = sorted({a.path for a in self.media_assets}
                                - set(self.asset_aliases))
        emitted_assets = set(self.asset_aliases.values())
        same_occurrences = ready_links == [self.asset_aliases.get(link, link) for link in original_links]
        paths_present = all(link in emitted_assets
                            for link in ready_links)
        roundtrip = self.compressed.verified and self._original_markdown_restored()
        reference_result = self.experimental_reference_result()
        reference_exact = (decode_shared_text(reference_result.text) == self.compressed.baseline
                           if reference_result.method == 'experimental_shared_adt' else True)
        return {
            'original_file_bytes_retained_in_full_export': True,
            'converted_markdown_exactly_reconstructed': roundtrip,
            'model_ready_image_reference_occurrences_preserved': same_occurrences,
            'model_ready_asset_references_resolve': paths_present and not missing_assets,
            'missing_packaged_assets': missing_assets,
            'model_ready_is_lossless_original_document': False,
            'model_ready_is_semantically_proven_equivalent': False,
            'model_ready_uses_readable_statement_references': not self.prompt_mode and 'ast_adt' in self.model_ready_selection[0],
            'model_ready_uses_exact_phrase_glossary': self._selected_phrase is not None,
            'phrase_glossary_exactly_expands_to_selected_base': self._selected_phrase.exact_roundtrip if self._selected_phrase else True,
            'model_ready_uses_neural_semantic_consolidation': self.model_ready_selection[0].startswith('neural_ast_adt'),
            'canonical_dispatch_available': True,
            'experimental_references_exactly_decodable': reference_exact,
            'experimental_references_llm_comprehension_proven': False,
            'ocr_requested': self.ocr_requested,
            'ocr_available': self.ocr_status().get('available', False),
            'ocr_recognition_verified': False,
            'audio_exact_source_reconstruction': self.audio_result is not None,
            'audio_requires_capable_model': self.audio_result is not None,
            'safe_for_model_handoff': bool(roundtrip and same_occurrences and paths_present and not missing_assets),
            'note': ('The full export preserves original source bytes; the AST/ADT codec reconstructs converted Markdown. '
                     'Conversion can omit layout, drawings, metadata and other content. '
                     'Model response meaning/equivalence requires testing with real models.'),
        }

    def dispatch_payload(self, mode: str = 'safe', include_image_data: bool = False)->dict:
        """Provider-neutral, decoded model input and separately described assets."""
        if mode not in {'safe', 'optimized', 'references', 'canonical'}:
            raise ValueError('Mode must be safe, optimized, references, or canonical')
        if not self.handoff_audit()['safe_for_model_handoff']:
            raise ValueError('Handoff integrity check failed; do not route incomplete content')
        text=(self.optimized_readable() if mode == 'optimized' else
              self.experimental_reference_text() if mode == 'references' else
              self.markdown.markdown if mode == 'canonical' else self.model_ready())
        # Inline images are opt-in because binary base64 can make JSON enormous.
        unique_assets = []
        visited = set()
        for asset in self.media_assets:
            alias = self.asset_aliases[asset.path]
            if alias in visited:
                continue
            visited.add(alias)
            mime = mimetypes.guess_type(alias)[0] or 'application/octet-stream'
            item = {'path':'assets/'+alias, 'url':f'/v1/jobs/{self.id}/assets/{alias}',
                    'mime_type':mime, 'bytes':len(asset.optimized),
                    'sha256':sha256(asset.optimized).hexdigest()}
            if include_image_data:
                if len(asset.optimized) > 10*1024*1024:
                    raise ValueError('Inline images larger than 10 MB are not supported; fetch the asset URL instead')
                item['base64_data'] = base64.b64encode(asset.optimized).decode('ascii')
                item['data_url'] = f'data:{mime};base64,' + item['base64_data']
            unique_assets.append(item)
        return {
            'job_id': self.id,
            'filename': self.filename,
            'format': 'markdown',
            'mode': mode,
            'handoff_audit': self.handoff_audit(),
            'text': text,
            'estimated_or_exact_text_tokens': self._counter().count(text),
            'token_count_exact': self._counter().exact,
            'tokenizer': self._counter().name,
            'contains_opaque_adt_references': False,
            'readable_statement_references': mode == 'safe' and not self.prompt_mode and 'ast_adt' in self.model_ready_selection[0],
            'neural_semantic_consolidation_used': mode == 'safe' and self.model_ready_selection[0].startswith('neural_ast_adt'),
            'canonical_mode_available': True,
            'experimental_shared_references': mode == 'references' and self.experimental_reference_result().method == 'experimental_shared_adt',
            'reference_semantics_not_model_validated': mode == 'references' or (mode == 'safe' and not self.prompt_mode and ('phrase_adt' in self.model_ready_selection[0] or 'ast_adt' in self.model_ready_selection[0])),
            'exact_phrase_glossary': mode == 'safe' and self._selected_phrase is not None,
            'images': unique_assets,
            'audio': ([{**self.audio_result.manifest(),
                        'mime_type':'audio/wav',
                        'url':f'/v1/jobs/{self.id}/audio',
                        'compressed_url':f'/v1/jobs/{self.id}/audio-packet',
                        'requires_audio_capable_model':True}] if self.audio_result else []),
            'audio_token_cost_included':False,
            'image_delivery': 'base64_inline' if include_image_data else 'fetch_url',
            'image_token_cost_included': False,
            'image_token_cost_note': 'Vision/image tokens are billed by the selected provider and are not captured by Markdown reference counts.',
            'image_format_compatibility_note': 'The routing service must check whether the selected provider supports each image MIME type; SVG, GIF, TIFF, ICO, HEIF and AVIF may require a safe provider-compatible conversion. No conversion is claimed here.',
            'optimized_readable_available': True,
            'notice': ('Experimental mode: language models may not expand shared definitions correctly. Verify against decoded input. ' if mode == 'references' else '') + ('Exact phrase glossary is self-contained; its expansion is verified by software, not downstream model comprehension. ' if mode == 'safe' and self._selected_phrase else '') + ('Send the decoded WAV to an audio-capable model; the Markdown describes metadata only. Audio bytes are not model tokens. ' if self.audio_result else '') + 'Use text as model input and send image bytes separately using a provider-supported image modality. ZIP and ADT1 files are transport formats, not text-token savings.',
        }

    @cached_property
    def _transport_cached(self):
        return encode_transport(self.markdown.markdown, self.compressed.compact)

    def transport(self):
        return self._transport_cached

    def _counter(self):
        return self._token_counter

    @cached_property
    def _token_counter(self):
        from .tokenizer import TokenCounter
        return TokenCounter()

    def summary(self)->dict:
        return dict(self._summary_cached)

    @cached_property
    def _summary_cached(self)->dict:
        tree=self.markdown.tree
        readable_result = self.optimized_readable_result()
        model_ready_tokens=self._counter().count(self.model_ready())
        ref_result = self.experimental_reference_result()
        baseline_tokens=self._counter().count(self.original_markdown)
        simplified, simplified_count = optimize_generated_image_nodes(self.markdown.markdown)
        return {
            'job_id':self.id,'file_name':self.filename,'original_file_bytes':len(self.source),
            'audio':self.audio_result.manifest() if self.audio_result else None,
            'audio_bytes_before':self.audio_result.original_bytes if self.audio_result else 0,
            'audio_bytes_after':len(self.audio_result.packet) if self.audio_result else 0,
            'audio_model_tokens_measured':False,
            'text_tokens_are_audio_metadata_only':self.audio_result is not None,
            'markdown_bytes':len(self.original_markdown.encode()),
            'optimized_markdown_bytes':len(self.markdown.markdown.encode()),
            'original_converted_markdown_tokens':baseline_tokens,
            'short_asset_references':len(self.asset_aliases),
            'short_asset_paths_exactly_reversible':self._original_markdown_restored(),
            'image_link_reference_sidecar_in_zip': True,
            'plain_model_ready_tokens':model_ready_tokens,
            'selected_model_ready_method':self.model_ready_selection[0],
            'neural_run_status':getattr(self, '_neural_status', 'not_run'),
            'neural_groups_formed':getattr(self, '_neural_groups', 0),
            'neural_nli_pairs_checked':getattr(self, '_neural_pairs_checked', 0),
            'neural_diagnostics': {k: v for k, v in asdict(self._neural_result).items() if k != 'text'} if hasattr(self, '_neural_result') else {},
            'prompt_mode':self.prompt_mode,
            'prompt_pruned_instructions':getattr(getattr(self,'_neural_result',None),'prompt_pruned_instructions',0) if self.model_ready_selection[0]=='neural_ast_adt_prompt_pruning' else 0,
            'prompt_context_pairs_checked':getattr(getattr(self,'_neural_result',None),'prompt_context_pairs_checked',0),
            'model_ready_reference_groups': (0 if self.prompt_mode else (getattr(self, '_exact_result', getattr(self, '_neural_result', None)).groups if self.model_ready_selection[0].startswith('exact_ast_adt') else self._neural_result.groups if self.model_ready_selection[0].startswith('neural_ast_adt') else 0) + (self._selected_phrase.groups if self._selected_phrase else 0)),
            'model_ready_ast_adt_tokens_saved': self._routed_adt_tokens_saved,
            'model_ready_neural_incremental_tokens_saved': self._neural_net_tokens_saved,
            'model_ready_exact_phrase_eligible_spans': self._phrase_eligible_spans,
            'model_ready_phrase_groups': self._selected_phrase.groups if self._selected_phrase else 0,
            'model_ready_phrase_occurrences': self._selected_phrase.occurrences if self._selected_phrase else 0,
            'model_ready_phrase_tokens_saved': self._selected_phrase.tokens_before - self._selected_phrase.tokens_after if self._selected_phrase else 0,
            'model_ready_phrase_roundtrip': self._selected_phrase.exact_roundtrip if self._selected_phrase else True,
            'model_ready_phrase_interpretation_verified': False,
            'stage_seconds': dict(self.stage_seconds),
            'execution_profile':self.profile,'ocr_workers':self.ocr_workers,'ocr_tasks':self.ocr_tasks,'ocr_cache_hits':self.ocr_cache_hits,
            'model_ready_code_tokens_saved':self._code_tokens_saved,
            'model_ready_code_ast_whitespace':self.model_ready_selection[0]=='python_ast_whitespace',
            'neural_assistance':__import__('askly_layer.neural_factoring', fromlist=['neural_status']).neural_status(),
            'generated_image_alt_nodes_available': simplified_count,
            'generated_image_alt_nodes_minified': simplified_count if '![](' in self.model_ready() else 0,
            'optimized_structural_markdown_tokens': self._counter().count(simplified),
            'original_converted_to_model_ready_reduction_percent':round(100*(baseline_tokens-model_ready_tokens)/baseline_tokens,2) if baseline_tokens else 0,
            'original_file_sha256':sha256(self.source).hexdigest(),
            'output_format':'ADT1+Markdown' if self.compressed.entries else 'Markdown',
            'ast_adt_text_only_token_savings_percent': self.compressed.to_dict()['token_reduction_percent'],
            'ast_adt_text_only_tokens_saved': self.compressed.tokens_before - self.compressed.tokens_after,
            'asset_path_and_formatting_savings_are_separate': True,
            'compressed_bytes':self.compressed.bytes_after,
            'markdown_ast':{'nodes':self.markdown.syntax_nodes,'headings':self.markdown.headings,'list_nodes':self.markdown.list_nodes,'code_blocks':self.markdown.code_blocks, 'source_tree_kinds': dict(MarkdownAST(self.markdown.markdown).kind_counts)},
            'adt':self.compressed.to_dict(),
            'document_nodes':len(tree.ordered_nodes()),
            'original_media_assets':len(tree.assets),
            'packaged_unique_images':len(set(self.asset_aliases.values())),
            'embedded_media_resources':len(self.media_assets),
            'deduplicated_media_resources':len(self.media_assets)-len(set(self.asset_aliases.values())),
            'image_bytes_before':sum(len(a.original) for a in self.media_assets),
            'image_bytes_after':sum(len(a.optimized) for a in self.media_assets),
            'image_bytes_saved':sum(len(a.original)-len(a.optimized) for a in self.media_assets),
            'image_assets': [a.manifest() for a in self.media_assets],
            'model_ready_includes_image_bytes': False,
            'model_readable_optimizer': readable_result.method,
            'optimized_readable_tokens': readable_result.tokens_after,
            'optimized_readable_reduction_percent': round(100*(baseline_tokens-readable_result.tokens_after)/baseline_tokens,2) if baseline_tokens else 0,
            'optimized_readable_bytes': len(readable_result.text.encode('utf-8')),
            'optimized_model_mode_is_optional': True,
            'experimental_references_tokens': ref_result.tokens_after,
            'experimental_references_tokens_saved': ref_result.tokens_before-ref_result.tokens_after,
            'experimental_references_method': ref_result.method,
            'experimental_references_exact_recovery': ref_result.verified,
            'experimental_references_dictionary_entries': ref_result.entries,
            'experimental_references_note': ref_result.reason,
            'experimental_references_validated_by_llm': False,
            'readable_candidates_checked': readable_result.candidates_checked,
            'readable_markdown_exactly_reversible': False,
            'canonical_adt_exactly_reversible': self.compressed.verified,
            'image_assets_packaged': True,
            'model_ready_text_tokens':model_ready_tokens,
            'model_ready_token_reduction_percent':round(100*(baseline_tokens-model_ready_tokens)/baseline_tokens,2) if baseline_tokens else 0,
            'exact_markdown_reconstruction_verified':self.compressed.verified and self._original_markdown_restored(),
            'model_ready_bytes':len(self.model_ready().encode('utf-8')),
            'model_ready_plus_image_bytes':len(self.model_ready().encode('utf-8'))+sum(len(a.optimized) for a in self.media_assets),
            'transport_gzip_bytes':len(self.transport().data),
            'structural_transport_method':self.transport().method,
            'structural_transport_bytes':len(self.transport().data),
            'structural_transport_reduction_percent':self.transport().reduction_percent,
            'gzip_plain_markdown_bytes':self.transport().markdown_gzip_bytes,
            'gzip_adt_dictionary_bytes':self.transport().adt_gzip_bytes,
            'adt_gzip_beats_plain_gzip':self.transport().adt_gzip_bytes < self.transport().markdown_gzip_bytes,
            'structural_transport_exact_recovery':self.transport().verified,
            'transport_gzip_is_model_readable':False,
            'model_ready_reference_format': 'readable_in_place_statement_or_exact_phrase_references_when_beneficial',
            'model_ready_contains_self_contained_phrase_dictionary': self._selected_phrase is not None,
            'adt_dictionary_used_in_downstream_input': False,
            'adt_transport_tokens_after': self.compressed.tokens_after,
            'adt_transport_token_reduction_percent': self.compressed.to_dict()['token_reduction_percent'],
            'content_integrity_audit': self.content_integrity_audit(),
            'ocr_status': self.ocr_status(),
            'ocr_requested': self.ocr_requested,
            'ocr_transcripts_extracted': sum(1 for node in tree.ordered_nodes() if node.kind == 'ocr_unverified'),
            'ocr_transcripts_unverified': True,
            'ocr_confidence_medians': [n.metadata.get('ocr_confidence_median') for n in tree.ordered_nodes() if n.kind == 'ocr_unverified'],
            'image_ocr_ast_route': PurePosixPath(self.filename.lower()).suffix in IMAGE_EXTENSIONS,
            'handoff_audit': self.handoff_audit(),
            'model_text_token_count_worse_than_converted': model_ready_tokens > baseline_tokens,
            'image_input_token_usage_measured': False,
            'image_text_placeholder_savings_are_not_image_token_savings': True,
            'page_repeated_statement_factoring_is_model_semantics_unverified': True,
            'page_factoring_active_in_model_ready':self.model_ready_selection[0].startswith('exact_ast_adt'),
            'model_ready_ast_layout_normalized': 'layout_ast' in self.model_ready_selection[0],
            'neural_factoring_active_in_model_ready':self.model_ready_selection[0].startswith('neural_ast_adt'),
            'code_ast_compacted': self.markdown.code_ast_compacted,
            'source_code_structure': [n.metadata['structural_analysis'] for n in tree.ordered_nodes() if n.kind == 'code' and 'structural_analysis' in n.metadata][:20],
            'code_ast_rewrite_opt_in_only': True,
            'warnings':self.markdown.warnings,
            'original_file_preserved':True,
            'full_text_retained_in_reconstruction':True,
            'media_embedded_in_compact_payload':False,
            'compact_transport_is_direct_model_input':False,
        }

    def ocr_status(self) -> dict:
        from .ocr_health import ocr_status
        return ocr_status()

    def content_integrity_audit(self) -> dict:
        return dict(self._content_integrity_cached)

    @cached_property
    def _content_integrity_cached(self) -> dict:
        from .content_audit import audit_document
        return audit_document(self.filename, self.source, self.markdown.tree,
                              {asset.path for asset in self.media_assets})

    def _write_package(self, include_original: bool) -> bytes:
        """Two real packages: slim model-payload transport versus full audit/recovery."""
        result = self.summary()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.writestr('payload/model_ready.md', self.model_ready())
            z.writestr('payload/manifest.json', json.dumps(result, indent=2, ensure_ascii=False))
            z.writestr('payload/content_audit.json',json.dumps(self.content_integrity_audit(),indent=2,ensure_ascii=False))
            z.writestr('payload/structural_transport.askly', self.transport().data)
            # Occurrence mapping is essential for exact path restoration when
            # identical embedded images share a single optimized ZIP resource.
            from .path_optimizer import image_link_sources
            z.writestr('payload/asset_reference_map.json', json.dumps({
                'format': 'askly_image_reference_map_v1',
                'original_image_link_sources': image_link_sources(self.original_markdown),
                'aliases': self.asset_aliases,
            }, ensure_ascii=False, separators=(',', ':')))
            written=set()
            for asset in self.media_assets:
                target='payload/assets/'+self.asset_aliases[asset.path]
                if target not in written:
                    z.writestr(target, asset.optimized)
                    written.add(target)
            if self.audio_result:
                z.writestr('payload/audio/'+self.audio_result.filename,self.audio_result.packet,compress_type=zipfile.ZIP_STORED)
            if include_original:
                z.writestr('payload/optimized_model_readable.md', self.optimized_readable())
                z.writestr('payload/experimental_model_references.md', self.experimental_reference_text())
                z.writestr('payload/compact.md', self.compressed.compact)
                z.writestr('payload/compact.adt.gz', gzip.compress(self.compressed.compact.encode('utf-8'), mtime=0))
                z.writestr('payload/readable.md', self.markdown.markdown)
                z.writestr('payload/original_converted.md', self.original_markdown)
                z.writestr('original/'+os.path.basename(self.filename), self.source)
            z.writestr('README.txt',
                'Use payload/model_ready.md with the associated payload/assets/ directory. '
                'Its image references use reversible, short file names documented by the manifest. '
                'The payload/structural_transport.askly file can be decoded by the Python transport.decode_transport function. '
                'It is not readable directly by AI models and is not a token saving. '
                + ('Audio: decode payload/audio/ using python -m askly_layer.audio_delta decode INPUT OUTPUT.wav; route decoded WAV, not the packet. ' if self.audio_result else '')
                + ('Full source and reversible ADT text are included.\n' if include_original else
                   'Lightweight ZIP intentionally contains only model-ready Markdown, images, manifest.\n'))
        return buffer.getvalue()

    def output_zip(self) -> bytes:
        return self._write_package(include_original=True)

    def slim_zip(self) -> bytes:
        return self._write_package(include_original=False)

class CompressionService:
    def __init__(self,profile:str='full',ocr_workers:int|None=None,repository=None):
        if profile not in {'full','fast'}:raise ValueError('Unknown execution profile')
        self.profile=profile
        self.repository=repository
        count = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 2
        self.ocr_workers=max(1,min(8,ocr_workers or count)) if profile=='fast' else 1
        self.jobs:dict[str,Job]={}
        self.codec=ADTCodec()

    def compress_file(self,filename:str,data:bytes,*,ocr:bool=False,code_compact:bool=False,prompt:bool=False)->Job:
        if prompt and PurePosixPath(filename.lower()).suffix not in {'.txt','.md','.markdown'}:
            raise ValueError('Prompt mode requires plain text or Markdown')

        t0=perf_counter()
        converter=DocumentToMarkdown(ocr=ocr,ocr_workers=self.ocr_workers)
        output=converter.convert(filename,data,code_compact=code_compact)
        if not output.markdown.strip() and output.tree.assets:
            output.warnings.append('No text extracted. Original visual content retained; compact text is not a replacement for the original image or scan.')
        original_markdown=output.markdown
        t1=perf_counter()
        media=collect_assets(filename,data,**({'preserve_original':PurePosixPath(filename.lower()).suffix not in IMAGE_EXTENSIONS,
            'pdf_image_cache':converter.extractor.pdf_image_cache,
            'preview_paths':{a['path'] for a in output.tree.assets if 'path' in a and a['path'].startswith('pdf/page_')}}
            if self.profile=='fast' else {}))
        t2=perf_counter()
        audio_result=DeltaEncoder.encode(data) if PurePosixPath(filename.lower()).suffix in AUDIO_EXTENSIONS else None
        audio_seconds=perf_counter()-t2 if audio_result else 0.0
        t2_audio=perf_counter()
        aliases={}
        by_digest={}
        for index, asset in enumerate(media, start=1):
            ext=PurePosixPath(asset.path).suffix.lower()
            digest=sha256(asset.optimized).hexdigest()
            if digest not in by_digest:
                by_digest[digest]=f'a/{len(by_digest)+1}{ext}'
            aliases[asset.path]=by_digest[digest]
        # AST-level rewrite: shorten only native image-target nodes, never literal
        # text, code or user-authored references. Preserve a reversible mapping.
        from .path_optimizer import shorten_image_links
        optimized=shorten_image_links(original_markdown,aliases)
        if optimized!=original_markdown:
            output.markdown=optimized
        identifier='job_'+uuid4().hex[:16]
        # Choose image aliases only when doing so does not increase the
        # complete converted Markdown token count. This is especially important
        # for image-only input, where an alias can tokenize worse than image.jpg.
        from .tokenizer import TokenCounter
        counter = TokenCounter()
        if (counter.count(optimized), len(optimized.encode('utf-8'))) > (counter.count(original_markdown), len(original_markdown.encode('utf-8'))):
            aliases = {asset.path: asset.path for asset in media}
            optimized = original_markdown
            output.markdown = original_markdown
            output.warnings.append('Image aliases skipped because they increased model-readable text tokens.')
        if media:
            output.warnings.append('Original image bytes are retained in preservation output; standalone assets may be losslessly optimized. ZIP bytes are not model tokens.' if self.profile=='fast' else 'Image files are included in the ZIP as losslessly optimized assets; ZIP bytes are not model tokens.')
        t3=perf_counter()
        candidates=MarkdownAST(output.markdown).candidates()
        t4=perf_counter()
        encoded=(self.codec.compress_fast if self.profile=='fast' else self.codec.compress)(output.markdown,subtree_candidates=candidates)
        t5=perf_counter()
        job=Job(identifier,os.path.basename(filename),data,output,encoded,media,original_markdown,aliases,ocr_requested=ocr,profile=self.profile,ocr_workers=self.ocr_workers,ocr_tasks=converter.extractor.ocr_tasks,ocr_cache_hits=converter.extractor.ocr_cache_hits,audio_result=audio_result,prompt_mode=prompt,stage_seconds={'conversion_ocr':round(t1-t0,3), 'asset_processing':round(t2-t1,3), 'audio_delta':round(audio_seconds,3), 'image_aliases':round(t3-t2_audio,3), 'canonical_ast':round(t4-t3,3), 'canonical_codec':round(t5-t4,3)})
        if not job._original_markdown_restored():
            raise AssertionError('Image references do not round-trip exactly')
        if self.repository is not None:
            self.repository.save(identifier,'prompt' if prompt else 'file',job.filename,data,job.output_zip(),job.summary())
        with _JOB_LOCK:
            while len(self.jobs)>=30:
                self.jobs.pop(next(iter(self.jobs)))
            self.jobs[identifier]=job
        return job

    def compress_text(self,text:str,filename:str='input.md')->Job:
        return self.compress_file(filename,text.encode('utf-8'))

    def compress_prompt(self,text:str,filename:str='prompt.txt')->Job:
        return self.compress_file(filename,text.encode('utf-8'),prompt=True)

    def get(self,identifier:str)->Job:
        with _JOB_LOCK:
            if identifier not in self.jobs:raise KeyError('Unknown or expired job; upload again')
            return self.jobs[identifier]
