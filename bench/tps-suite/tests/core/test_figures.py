from pathlib import Path
from tps_suite.core.figures import DARK,LIGHT,RISO,render_bars,write_figure

def test_immutable_theme_and_vector_pdf(tmp_path):
    svg=render_bars('A & B',[('trial',2)],DARK,css_variables=True)
    assert 'var(--fig-ink' in svg and 'A &amp; B' in svg
    web,pdf=tmp_path/'web.svg',tmp_path/'print.pdf'
    write_figure('Test',[('trial',2)],web,pdf)
    assert pdf.read_bytes().startswith(b'%PDF') and 'var(--fig-' in web.read_text()
    assert LIGHT.name=='light' and RISO.name=='riso'

def test_bad_values_and_cli(tmp_path):
    import json, pytest
    from tps_suite.core.figures import main
    with pytest.raises(ValueError): render_bars('x',[],LIGHT)
    data=tmp_path/'data.json'; data.write_text(json.dumps({'title':'T','values':[['x',1]]}))
    assert main([str(data),'--svg',str(tmp_path/'x.svg'),'--pdf',str(tmp_path/'x.pdf')])==0
