from pathlib import Path
from test_prompt_ast import Mini,NLI
from askly_layer.prompt_ast import factor_prompt

def test_exact_duplicates_survive_context_false_negative():
    text='Explain cloud computing. Explain cloud computing. Provide practical examples. Provide practical examples.'
    result=factor_prompt(text,model_pair=(Mini(),NLI(lambda a,b:False)))
    assert result.text=='Explain cloud computing. Provide practical examples.'
    assert result.exact_groups==2

def test_empty_ui():
    from interactive_ui import compress_input
    assert compress_input('',None,True)[2]['status']

def test_combined_ui(tmp_path,monkeypatch):
    import interactive_ui,zipfile
    from types import SimpleNamespace
    class Service:
        def __init__(self,**kwargs): pass
        def compress_file(self,name,data,**kwargs):
            text=data.decode()
            return SimpleNamespace(original_markdown=text,model_ready=lambda:text,summary=lambda:{'name':name},output_zip=lambda:b'fixture')
    monkeypatch.setattr(interactive_ui,'CompressionService',Service)
    monkeypatch.setenv('ASKLY_DB_PATH',str(tmp_path/'db.sqlite'))
    path=tmp_path/'sample.txt';path.write_text('attachment text')
    before,after,metrics,details,output=interactive_ui.compress_input('Explain this.',str(path),True)
    assert 'Explain this.' in before and 'attachment text' in after
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist())=={'prompt.zip','attachment.zip'}
