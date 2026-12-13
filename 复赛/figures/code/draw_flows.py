"""Author the three print-ready workflow figures as editable Draw.io diagrams."""
from pathlib import Path
import subprocess
from xml.etree.ElementTree import Element,SubElement,ElementTree,indent
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
DRAWIO=Path("D:/Software/draw.io/draw.io.exe")
FONT="SimSun"
BASE=f"fontFamily={FONT};fontColor=#000000;strokeColor=#111111;strokeWidth=1.5;rounded=0;html=0;"
BOX=BASE+"whiteSpace=wrap;fillColor=#FFFFFF;fontSize=19;"
TITLE_SIZE=22
TITLE_PADDING=4
LABEL=(BASE+f"strokeColor=none;fillColor=#FFFFFF;fontSize={TITLE_SIZE};fontStyle=1;"
       f"align=left;spacing=0;spacingLeft={TITLE_PADDING};spacingRight={TITLE_PADDING};")
FRAME=BASE+"dashed=1;dashPattern=6 4;fillColor=none;"

class Diagram:
    def __init__(self,name,width,height):
        self.name=name
        self.doc=Element("mxfile",host="Electron")
        page=SubElement(self.doc,"diagram",name=name)
        grid=SubElement(page,"mxGraphModel",page="1",pageWidth=str(width),pageHeight=str(height))
        self.root=SubElement(grid,"root")
        SubElement(self.root,"mxCell",id="0")
        SubElement(self.root,"mxCell",id="1",parent="0")
        self.count=1
    def block(self,text,x,y,w,h,style=BOX):
        self.count+=1
        cell=SubElement(self.root,"mxCell",id=str(self.count),value=text,style=style,vertex="1",parent="1")
        SubElement(cell,"mxGeometry",x=str(x),y=str(y),width=str(w),height=str(h),attrib={"as":"geometry"})
        return str(self.count)
    def group(self,title,x,y,w,h):
        self.block("",x,y,w,h,FRAME)
        if title:
            # The Chinese title characters and full-width spaces each occupy one em.
            title_width=len(title)*TITLE_SIZE+2*TITLE_PADDING
            self.block(title,x+13,y-13,title_width,24,LABEL)
    def arrow(self,a,b,axis="vertical",exit=None,entry=None):
        self.count+=1
        if axis=="vertical":
            ex,ey,ix,iy=.5,1,.5,0
        else:
            ex,ey,ix,iy=1,.5,0,.5
        if exit is not None:
            ex,ey=exit
        if entry is not None:
            ix,iy=entry
        style=BASE+f"edgeStyle=orthogonalEdgeStyle;endArrow=block;endFill=1;exitX={ex};exitY={ey};entryX={ix};entryY={iy};"
        cell=SubElement(self.root,"mxCell",id=str(self.count),style=style,edge="1",parent="1",source=a,target=b)
        SubElement(cell,"mxGeometry",relative="1",attrib={"as":"geometry"})
    def strip(self,texts,x,y,w,h,gap,axis="horizontal"):
        ids=[self.block(t,x+(w+gap)*i if axis=="horizontal" else x,y+(h+gap)*i if axis=="vertical" else y,w,h) for i,t in enumerate(texts)]
        for a,b in zip(ids,ids[1:]):
            self.arrow(a,b,axis)
        return ids
    def save(self):
        dest=OUT/(self.name+".drawio")
        indent(self.doc)
        ElementTree(self.doc).write(dest,encoding="utf-8",xml_declaration=True)
        for ext,extra in (("svg",["--svg-theme","light"]),("pdf",["--crop"])):
            output=OUT/(self.name+"."+ext)
            subprocess.run([str(DRAWIO),"--export","--format",ext,"--border","8",*extra,
                            "--output",str(output),str(dest)],check=True,timeout=50)
            assert output.stat().st_size>1200
        png_prefix=OUT/self.name
        subprocess.run(["pdftoppm","-r","330","-png","-singlefile",str(output),str(png_prefix)],
                       check=True,timeout=30)
        with Image.open(png_prefix.with_suffix(".png")) as raster:
            raster.verify()

def main():
    d=Diagram("f01_framework",920,520)
    d.group("数据核对",12,20,888,79)
    top=d.block("统一酒款编号、核对测量尺度与缺失、恢复感官均分",65,47,783,33)
    d.group("问题一　低醇风味瓶颈",26,125,415,244)
    d.group("问题二　缺测条件下的质量预警",470,125,415,244)
    a=d.strip(["核验低醇与全醇参照","化学模块与感官尺度","拟合差分解与支持域","留风格反证与外部秩对照"],47,150,373,35,18,"vertical")
    b=d.strip(["折内秩变换与化学恢复","风格、评分与代理风险","联合校准与缺测压力检验","有限预算下的自适应选测"],491,150,373,35,18,"vertical")
    # Enter the two columns to the right of their titles.
    d.arrow(top,a[0],exit=((289-65)/783,1),entry=((289-47)/373,0))
    d.arrow(top,b[0],exit=((827-65)/783,1),entry=((827-491)/373,0))
    d.group("证据汇总",12,398,888,78)
    bottom=d.block("报告诊断范围、预测误差与覆盖，说明生产验证所需证据",65,423,783,34)
    d.arrow(a[-1],bottom,entry=(.215,0))
    d.arrow(b[-1],bottom,entry=(.783,0))
    d.save()

    d=Diagram("data_flow",950,150)
    d.group("原始数据与模型输入",12,20,907,105)
    d.strip(["酒款键和风格\n对齐核验","化学量尺与\n缺测编码","重复品评汇总\n0–6 分","225 化学字段\n40 项感官","模型输入与\n描述展示分离"],30,56,159,46,18)
    d.save()

    d=Diagram("fold_flow",950,154)
    d.group("按酒款隔离的联合预测",12,20,907,105)
    d.strip(["外层划分\n开发／校准／留出","内拟合\n秩变换与建模","内验证\n选头与参数","校准集\n风险与联合区域","留出评分\n误差、命中和宽度"],30,56,159,48,18)
    d.save()

if __name__=="__main__":main()
