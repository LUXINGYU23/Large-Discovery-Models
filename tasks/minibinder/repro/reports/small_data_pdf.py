"""Render the small-data Markdown report as an A4 Chinese technical report."""
import argparse
import html
from pathlib import Path
import re


def render(source, destination, font):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    pdfmetrics.registerFont(TTFont('ChineseReport',str(font)))
    normal=ParagraphStyle('normal',fontName='ChineseReport',fontSize=10,leading=16,spaceAfter=8,wordWrap='CJK')
    heading=ParagraphStyle('heading',parent=normal,fontSize=13,leading=19,spaceBefore=15,spaceAfter=8,keepWithNext=True)
    title=ParagraphStyle('title',parent=normal,fontSize=18,leading=26,spaceAfter=18)
    small=ParagraphStyle('small',parent=normal,fontSize=8,leading=12,spaceAfter=3)
    source=Path(source); destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    lines=source.read_text(encoding='utf8').splitlines();flow=[];table=[];code=False
    def paragraph(text,style=normal):
        text=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',text)
        text=text.replace('**','').replace('`','').replace('²','^2').replace('⁴','^4')
        return Paragraph(html.escape(text),style)
    def flush():
        if not table:return
        rows=[[paragraph(c,small) for c in row] for row in table]
        t=Table(rows,colWidths=[480/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eff4')),
            ('LINEBELOW',(0,0),(-1,0),.5,colors.grey),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        flow.extend([t,Spacer(1,8)]);table.clear()
    for line in lines:
        if line.startswith('```'):
            flush();code=not code;continue
        if line.startswith('|') and not code:
            cols=[c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r'[:\- ]+',c) for c in cols):continue
            table.append(cols);continue
        flush()
        if not line.strip():continue
        image=re.fullmatch(r'!\[.*?\]\((.*?)\)',line.strip())
        if image:
            p=source.parent/image.group(1)
            if p.exists():
                from PIL import Image as PILImage
                with PILImage.open(p) as im:w,h=im.size
                flow.append(Image(str(p),width=475,height=475*h/w))
            continue
        if line.startswith('# '):flow.append(paragraph(line[2:],title))
        elif line.startswith('## '):flow.append(paragraph(line[3:],heading))
        else:flow.append(paragraph(line,small if code else normal))
    flush()
    def footer(canvas,doc):
        canvas.setFont('ChineseReport',8);canvas.drawRightString(A4[0]-48,28,str(doc.page))
    SimpleDocTemplate(str(destination),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=45,bottomMargin=45,
                      title='六轮小数据规模下的多保真 GP 预测对照').build(flow,onFirstPage=footer,onLaterPages=footer)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--font',required=True)
    a=p.parse_args();render(a.source,a.destination,a.font)
