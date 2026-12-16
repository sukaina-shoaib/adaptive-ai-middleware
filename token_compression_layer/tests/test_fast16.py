from askly_layer.markdown_ast import prose_blocks
from askly_layer.prompt_ast import PromptAST

def test_wrapped_ocr_spans():
    source='> OCR transcription (unverified; original image authoritative):\n> A complete technical\n> statement continues here.\n> Another statement follows.\n'
    blocks=prose_blocks(source,include_ocr=True,ocr_paragraphs=True)
    assert len(blocks)==2
    assert blocks[0].text=='A complete technical statement continues here.'
    assert all(source[b.start:b.end]==b.literal for b in blocks)

def test_prompt_list_nodes_preserve_markers():
    source='- Explain the system. Explain the system.\n- Include a diagram.\n'
    tree=PromptAST(source)
    assert len(tree.nodes)==3
    assert tree.render(set())==source
    assert tree.render({tree.nodes[1].start})=='- Explain the system.\n- Include a diagram.\n'
