"""Consistent scientific export with portable CJK glyph geometry."""
from pathlib import Path
import re,json,hashlib
import matplotlib
from matplotlib.text import Text

CJK=r'\u3400-\u4dbf\u4e00-\u9fff'
def spaced(text):
    return re.sub(f'(?<=[{CJK}])(?=[{CJK}])','\u2009',text)

def save_figure(fig,stem):
    stem=Path(stem);stem.parent.mkdir(parents=True,exist_ok=True)
    for obj in fig.findobj(match=Text):
        value=obj.get_text()
        if re.search(f'[{CJK}]',value):obj.set_text(spaced(value))
    # Outlined SVG avoids Word substituting a different CJK font and advance width.
    # Figure geometry and font sizes remain those selected by each plot.
    with matplotlib.rc_context({'svg.fonttype':'path','pdf.fonttype':42,'savefig.facecolor':'white'}):
        for ext in ['png','svg','pdf']:
            fig.savefig(stem.with_suffix('.'+ext),dpi=360,bbox_inches='tight',pad_inches=.055)
    return [str(stem.with_suffix('.'+e)) for e in ['png','svg','pdf']]
