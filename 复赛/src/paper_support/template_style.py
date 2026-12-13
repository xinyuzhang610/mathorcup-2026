"""Build V2 from the contest template using generated figures and true three-line tables."""

from csv import DictReader
from pathlib import Path
import hashlib
import json
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parent
ROOT = PROJECT.parent.parent
RESULTS = PROJECT / 'results'
TEMPLATE = PROJECT / 'inputs/2026-官方论文模板.docx'
if not TEMPLATE.is_file():
    TEMPLATE = ROOT / 'references/official/2026-官方论文模板.docx'
REFERENCE_HASH = '04fd7918d973338cdb50318132dd00df213d3b7b044bc25ff29a5bda57150bd6'


def element(tag, **attrs):
    x = OxmlElement('w:'+tag)
    for name,val in attrs.items():
        x.set(qn('w:'+name),str(val))
    return x


def typography(style, name, east, size, bold=False):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0,0,0)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),east)


def set_styles(doc):
    normal=doc.styles['Normal']
    typography(normal,'Times New Roman','宋体',11)
    f=normal.paragraph_format
    f.first_line_indent=Cm(.74)
    f.space_after=Pt(5)
    f.line_spacing=1.26
    f.widow_control=True
    for role,east,pt in [('Title','黑体',18),('Heading 1','黑体',15),('Heading 2','黑体',12),('Heading 3','黑体',11)]:
        if role not in doc.styles:
            doc.styles.add_style(role,WD_STYLE_TYPE.PARAGRAPH,builtin=True)
        st=doc.styles[role]
        typography(st,'Times New Roman',east,pt,True)
        f=st.paragraph_format
        f.first_line_indent=Pt(0)
        f.keep_with_next=True
        f.space_before=Pt(11 if role!='Title' else 0)
        f.space_after=Pt(6)
        f.line_spacing=1.15
        if role=='Title':
            f.alignment=WD_ALIGN_PARAGRAPH.CENTER
        pp=st.element.get_or_add_pPr()
        for prop in ('pBdr','numPr','outlineLvl'):
            existing=pp.find(qn('w:'+prop))
            if existing is not None:
                pp.remove(existing)
        if role.startswith('Heading'):
            pp.append(element('outlineLvl',val=int(role[-1])-1))
    for role, font_size, indent in [('PaperCaption',9.5,0),('PaperReference',9.5,0),('PaperEquation',10.5,0),
                                     ('PaperCell',9.5,0),('PaperFront',14,0)]:
        if role not in doc.styles:
            doc.styles.add_style(role,WD_STYLE_TYPE.PARAGRAPH)
        st=doc.styles[role]
        typography(st,'Times New Roman','黑体' if role=='PaperFront' else '宋体',font_size,role=='PaperFront')
        f=st.paragraph_format
        f.first_line_indent=Cm(indent)
        f.line_spacing=1.16
        f.space_before=Pt(2)
        f.space_after=Pt(4)
        if role in ('PaperFront','PaperEquation'):
            f.alignment=WD_ALIGN_PARAGRAPH.CENTER
        if role=='PaperFront':
            f.keep_with_next=True


def field(p,instruction):
    run=p.add_run()
    run._element.append(element('fldChar',fldCharType='begin'))
    ins=element('instrText')
    ins.set(qn('xml:space'),'preserve')
    ins.text=' '+instruction+' '
    p.add_run()._element.append(ins)
    p.add_run()._element.append(element('fldChar',fldCharType='separate'))
    p.add_run('1' if instruction=='PAGE' else '目录')
    p.add_run()._element.append(element('fldChar',fldCharType='end'))


def setup_section(section, paged):
    section.page_width,section.page_height=Cm(21),Cm(29.7)
    section.left_margin,section.right_margin=Cm(2.5),Cm(2.5)
    section.top_margin,section.bottom_margin=Cm(2),Cm(2)
    section.footer_distance=Cm(1.2)
    section.header_distance=Cm(.8)
    section.different_first_page_header_footer=False
    for key in ('header','footer'):
        area=getattr(section,key)
        area.is_linked_to_previous=False
        for child in list(area._element):
            area._element.remove(child)
        p=area.add_paragraph()
        p.paragraph_format.first_line_indent=Pt(0)
        if key=='footer' and paged:
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            field(p,'PAGE')
    old=section._sectPr.find(qn('w:pgNumType'))
    if old is not None:
        section._sectPr.remove(old)
    if paged:
        section._sectPr.append(element('pgNumType',start=1,fmt='decimal'))



