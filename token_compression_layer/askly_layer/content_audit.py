"""Conservative audit of what a lightweight Markdown export can and cannot preserve.

This never declares the original visual layout to be retained. It produces
source-format inventory, warnings and coverage checks for model handoff.
"""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
from collections import Counter
import zipfile
from .source_tree import IMAGE_EXTENSIONS, CODE_EXTENSIONS


def audit_document(filename: str, source: bytes, tree, packaged_paths: set[str]) -> dict:
    suffix = Path(filename).suffix.lower()
    nodes = tree.ordered_nodes()
    emitted = Counter(n.kind for n in nodes)
    warnings: list[str] = []
    data = {
        'source_type': suffix,
        'extracted_node_types': dict(emitted),
        'packaged_image_resources': len(packaged_paths),
        'visual_equivalence_to_original': False,
        'converted_text_exactly_recovers_original_file': False,
        'warnings': warnings,
    }
    if suffix in ('.pptx', '.docx'):
        if not zipfile.is_zipfile(BytesIO(source)):
            warnings.append('Source is not a valid Office ZIP package; complete-source audit unavailable')
            data['audit_complete'] = False
            return data
        with zipfile.ZipFile(BytesIO(source)) as package:
            members = [i for i in package.infolist() if not i.is_dir()]
            media = [i for i in members if i.filename.startswith(('ppt/media/', 'word/media/'))]
            supported = {i.filename for i in media if i.filename.lower().endswith(
                tuple(sorted(IMAGE_EXTENSIONS)))}
            non_image = [i.filename for i in media if i.filename not in supported]
            external_or_nonimage = [i.filename for i in members if i.filename.startswith((
                'ppt/embeddings/', 'word/embeddings/', 'ppt/charts/', 'ppt/diagrams/',
                'ppt/slideLayouts/', 'ppt/slideMasters/', 'ppt/theme/', 'word/charts/'))]
            missing = sorted(supported - packaged_paths)
            data.update({
                'source_package_bytes': len(source),
                'package_entries': len(members),
                'package_media_resources': len(media),
                'package_supported_image_resources': len(supported),
                'packaged_image_resource_coverage': len(supported) - len(missing),
                'unpackaged_image_paths': missing[:30],
                'unpackaged_unsupported_media_paths': non_image[:30],
                'nontext_design_or_embedded_resource_count': len(external_or_nonimage),
            })
            if missing: warnings.append(f'{len(missing)} source image resources are missing from the lightweight package')
            if non_image: warnings.append(f'{len(non_image)} unsupported source media resources are not packaged')
            if external_or_nonimage: warnings.append('Charts, themes, embedded objects, masters or layouts are not reproduced by Markdown')
            if suffix == '.pptx':
                from pptx import Presentation
                p = Presentation(BytesIO(source))
                categories = Counter()
                grouped = []
                notes = 0
                for index, slide in enumerate(p.slides, start=1):
                    if slide.has_notes_slide:
                        note = slide.notes_slide.notes_text_frame
                        if note is not None and note.text.strip(): notes += 1
                    for shape in slide.shapes:
                        if shape.shape_type == 6: grouped.append(index)
                        if shape.shape_type == 3: categories['charts'] += 1
                        if shape.shape_type == 7: categories['ole_objects'] += 1
                        if shape.shape_type == 13: categories['pictures'] += 1
                        if shape.has_table: categories['tables'] += 1
                        if shape.has_text_frame and shape.text.strip(): categories['text_shapes'] += 1
                data['source_slide_count'] = len(p.slides)
                data['source_shape_types'] = dict(categories)
                data['source_notes_slides_with_text'] = notes
                data['slides_with_grouped_shapes'] = sorted(set(grouped))
                if grouped: warnings.append('Grouped-shape text and pictures are traversed recursively; other group visual formatting is not preserved')
                if categories['charts'] or categories['ole_objects']:
                    warnings.append('Chart series values are extracted when accessible; chart styling, charts without recoverable data, and OLE objects are not equivalent to Markdown')
                if notes: warnings.append('PowerPoint speaker notes are extracted where supported, but speaker-note formatting and media are not preserved')
                warnings.append('Slide positioning, background, animations, master layouts and typography are not preserved')
            else:
                warnings.append('DOCX page layout, headers, footers, floating shapes and embedded objects may be omitted')
    elif suffix == '.pdf':
        import pymupdf
        with pymupdf.open(stream=source, filetype='pdf') as pdf:
            cached_vector_count = tree.root.metadata.get('pdf_vector_drawing_count')
            vector_count = cached_vector_count if cached_vector_count is not None else 0
            link_count = 0
            annot_count = 0
            for page in pdf:
                if cached_vector_count is None:
                    try: vector_count += len(page.get_drawings())
                    except Exception: pass
                try: link_count += len(page.get_links())
                except Exception: pass
                try: annot_count += sum(1 for _ in (page.annots() or ()))
                except Exception: pass
            data.update({'source_page_count': len(pdf), 'vector_drawing_objects': vector_count,
                         'annotations': annot_count, 'links': link_count})
            if vector_count:
                previews = [a.get('path','') for a in tree.assets if a.get('path','').startswith('pdf/page_')]
                if previews:
                    warnings.append(f'PDF vector drawings represented by {len(previews)} supplemental raster page previews (not vector-exact); original PDF remains authoritative')
                else:
                    warnings.append('PDF vector drawings may be missing from Markdown; original PDF remains authoritative')
            if annot_count: warnings.append('PDF annotations are not represented by the Markdown conversion')
            warnings.append('PDF fonts, positioning, exact reading order and visual layout are not preserved')
    elif suffix in {'.wav','.wave'}:
        warnings.append('Markdown contains audio metadata only. Decode the separate lossless audio payload for playback or model routing.')
    elif suffix in IMAGE_EXTENSIONS:
        warnings.append('Image text requires OCR or image-capable downstream model; image bytes are packaged separately')
    elif suffix in CODE_EXTENSIONS:
        warnings.append('The full source is preserved; language-neutral lexical analysis is not proof of semantic-equivalent rewriting')
    data['content_complete_for_visual_reconstruction'] = False
    data['extracted_markdown_exact_recovery_supported'] = True
    return data
