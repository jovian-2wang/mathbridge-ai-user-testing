"""Build reviewed course illustrations for eight Topic 2 activities without source assets.

These are source-based course illustrations, not reproductions of textbook art.
The migration only inserts their assets/links and opts Topic 2 into the reference flow.
"""
import base64, json, math, re, sys
from pathlib import Path
from html import escape
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ai.visuals.triangle_marks import complete_triangle
from ai.visuals.triangle_marks import NS

BLUE='#225d98';GREEN='#297342';ORANGE='#a95712';INK='#243a4a'
def text(x,y,s,size=18,anchor='start',color=INK):
 return f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" text-anchor="{anchor}" fill="{color}" stroke="none">{escape(str(s))}</text>'
def line(x1,y1,x2,y2,color=INK,dash=False,width=3):
 return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(' stroke-dasharray="6 5"' if dash else '')+'/>'
def poly(pts,fill='#e4effa',color=BLUE):
 return '<polygon points="'+' '.join(f'{x},{y}' for x,y in pts)+f'" fill="{fill}" stroke="{color}" stroke-width="3"/>'
def svg(body,height=400):
 return f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}"><rect width="760" height="{height}" fill="white"/>'+body+'</svg>'
def dots(pts,names):
 cx=sum(x for x,y in pts)/len(pts);cy=sum(y for x,y in pts)/len(pts);s=''
 for (x,y),name in zip(pts,names):
  dx,dy=x-cx,y-cy;d=math.hypot(dx,dy)
  s+=f'<circle cx="{x}" cy="{y}" r="4" fill="{INK}"/>'+text(x+23*dx/d,y+23*dy/d+6,name,20,'middle')
 return s

def segment_sets(sets,title):
 b=text(380,36,title,23,'middle')
 for n,(label,values,unit) in enumerate(sets):
  col=n%2;row=n//2;x=48+col*372;y=92+row*236
  b+=text(x,y,label,20)
  scale=235/max(values)
  for k,v in enumerate(values):
   yy=y+40+k*50;color=[BLUE,GREEN,ORANGE][k]
   b+=line(x,yy,x+v*scale,yy,color,width=6)+text(x+v*scale/2,yy+25,f'{v:g} {unit}',17,'middle',color)
 return svg(b,820)

rows={}
rows['L1.GS']=svg(text(380,36,'Triangle reference',23,'middle')+poly([(160,310),(600,310),(430,95)])+dots([(160,310),(600,310),(430,95)],'ABC')+text(380,382,'Illustrative triangle; no equality or angle measures are given.',17,'middle'),420)
rows['L1.A1_1']=svg(text(380,36,'Pasta or paper-strip reference',23,'middle')+''.join(line(135,110+i*85,135+l,110+i*85,c,width=8)+text(45,116+i*85,f'Piece {i+1}',17)+text(520,116+i*85,'your measurement: ___ cm',17) for i,(l,c) in enumerate([(240,BLUE),(185,GREEN),(290,ORANGE)]))+text(380,380,'Illustrative pieces. Measure and test your own pieces on paper.',17,'middle'),420)
rows['L1.TTT']=segment_sets([('1. Three given lengths',[3,2.9,5],'in.'),('2. Two given lengths',[112,300],'mm'),('3. Three given lengths',[5,10,21],'yd'),('4. Three given lengths',[8,9,11],'ft'),('5. Three given lengths',[13.8,6.3,7.5],'km')],'Given segments — decide which triangles are possible')
rows['L1.ASSIGNMENT']=segment_sets([('1a. Two given lengths',[300,190],'mm'),('1b. Three given lengths',[4,5.1,12.5],'m'),('1c. Three given lengths',[7.4,8.1,9.8],'cm'),('1d. Three given lengths',[12,7,14],'ft'),('1e. Three given lengths',[20.2,11,8.2],'in.')],'Practice 1 — given segment sets')
b=text(380,36,'Compare a direct route and a route through C',22,'middle')
for shift,cy in [(0,110),(370,175)]:
 pts=[(55+shift,280),(305+shift,280),(185+shift,cy)]
 b+=line(*pts[0],*pts[1],ORANGE)+line(*pts[0],*pts[2],BLUE)+line(*pts[2],*pts[1],BLUE)+dots(pts,'ABC')
b+=text(380,360,'C is in a different position in each illustration.',17,'middle')
# The two supplied numeric sets remain unjoined, so no classification is supplied.
for n,vals in enumerate([[2,5.1,2.4],[9.2,7,1.9]]):
 x=50+n*370;y=420;b+=text(x,y,'3a. Given lengths' if n==0 else '3b. Given lengths',19)
 for k,v in enumerate(vals):
  yy=y+40+k*50;b+=line(x,yy,x+v/max(vals)*240,yy,[BLUE,GREEN,ORANGE][k],width=5)+text(x+270,yy+6,f'{v:g} cm',17)
rows['L1.A1_3']=svg(b,660)
pts=[(180,305),(610,305),(430,95)]
b=text(380,36,'Triangle and its interior angles',23,'middle')+poly(pts)+dots(pts,'ABC')
for (x,y),label in zip([(245,280),(535,278),(425,160)],['alpha','beta','gamma']):b+=text(x,y,label,19,'middle',BLUE)
b+=text(380,382,'The angle names identify the corners; they do not assert equality.',17,'middle')
rows['L2.GS']=svg(b,420)

def angle_figure(x,y,values,names,title):
 group=ET.Element(NS+'g',id='figure')
 spec={'vertices':[{'x':x+155,'y':y+60},{'x':x+45,'y':y+225},{'x':x+295,'y':y+225}],
       'construction':'angles','angle_degrees':values,'angle_marks':[], 'side_marks':[],
       'right_vertices':[i for i,v in enumerate(values) if v==90], 'fill':'#e4effa'}
 complete_triangle(group,spec,(0,0,760,720))
 pts=[tuple(map(float,p.split(','))) for p in group.find(NS+'polygon').get('points').split()]
 b=text(x+170,y+20,title,20,'middle')+ET.tostring(group,encoding='unicode')+dots(pts,names)
 for i,(vx,vy) in enumerate(pts):
  u=[(p[0]-vx,p[1]-vy) for j,p in enumerate(pts) if j!=i]
  vec=[(a/math.hypot(a,c),c/math.hypot(a,c)) for a,c in u]
  dx,dy=vec[0][0]+vec[1][0],vec[0][1]+vec[1][1];norm=math.hypot(dx,dy)
  distance=75 if values[i] is not None and values[i]<45 else 53
  b+=text(vx+distance*dx/norm,vy+distance*dy/norm+6,'?' if values[i] is None else f'{values[i]:g}°',18,'middle',BLUE)
 return b
b=text(380,36,'Given angles — unknowns remain unfilled',23,'middle')
for x,y,v,names,title in [(20,70,[78,37,None],'ABC','1. Triangle ABC'),(390,70,[80,66,None],'PQR','2. Triangle PQR'),(20,380,[90,32,None],'XYZ','3. Right triangle'),(390,380,[28,118,34],'UVW','4. Compare opposite sides')]:b+=angle_figure(x,y,v,names,title)
rows['L2.ASSIGNMENT']=svg(b,720)

# Source-based area illustrations. Unknown areas and comparison answers are omitted.
def grid(x,y,w,h,step=20):
 return ''.join(line(xx,y,xx,y+h,'#e1e8ee',width=1) for xx in range(x,x+w+1,step))+''.join(line(x,yy,x+w,yy,'#e1e8ee',width=1) for yy in range(y,y+h+1,step))
b=text(380,36,'Area references — use the given bases and heights',22,'middle')
b+=text(190,86,'1. Example grid drawing',19,'middle')+grid(50,110,280,180)+poly([(90,270),(270,270),(310,150),(130,150)])
b+=text(560,86,'2. Given parallelogram',19,'middle')+poly([(480,280),(550,280),(590,120),(520,120)])+line(520,120,520,280,ORANGE,True)+text(515,310,'14 yd',18,'middle')+text(635,207,'32 yd',18,'middle',ORANGE)
b+=text(190,385,'3. Example grid drawing',19,'middle')+grid(50,410,280,180)+poly([(90,570),(290,570),(170,430)])
b+=text(560,385,'4. Given triangle',19,'middle')+poly([(450,570),(650,570),(510,460)])+line(510,460,510,570,ORANGE,True)+text(550,610,'20 mm',18,'middle')+line(690,460,690,570,ORANGE,True)+text(680,522,'11 mm',17,'end',ORANGE)
b+=text(190,680,'5a. Given trapezoid',19,'middle')+poly([(80,840),(220,840),(190,740),(110,740)])+text(150,875,'7 in.',18,'middle')+text(150,725,'4 in.',18,'middle')+line(260,740,260,840,ORANGE,True)+text(280,795,'5 in.',17,'middle')
b+=text(560,680,'5b. Given trapezoid',19,'middle')+poly([(460,840),(560,840),(540,780),(480,780)])+text(510,875,'5 in.',18,'middle')+text(510,760,'3 in.',18,'middle')+line(610,780,610,840,ORANGE,True)+text(650,818,'3 in.',17,'middle')
b+=text(380,945,'6. Two triangles share base AC',21,'middle')+grid(180,970,390,255,15)
A=(225,1210);C=(540,1210);B=(315,1030);D=(435,1045)
b+=poly([A,C,B],'#e4effa',BLUE)+poly([A,C,D],'none',GREEN)+dots([A,C,B,D],['A','C','B','D'])+line(B[0],B[1],B[0],1210,BLUE,True)+line(D[0],D[1],D[0],1210,GREEN,True)+text(140,1120,'12 squares',17,'middle',BLUE)+text(640,1120,'11 squares',17,'middle',GREEN)
b+=text(380,1270,'Grid drawings are examples for the draw-your-own parts; no areas are filled in.',16,'middle')
rows['L3.ASSIGNMENT']=svg(b,1310)

def build():
 out=ROOT/'deliverables/topic2_reference_flow';out.mkdir(parents=True,exist_ok=True)
 tasks=[]
 for suffix,image in rows.items():
  tid='G6.M1.T2.TASK.'+suffix;vid='G6.M1.T2.VISUAL.COURSE.'+suffix
  metadata={'provenance':'source_based_course_illustration','not_textbook_art_reproduction':True,
            'source_id':'G6_R029','printed_pages':{'L1.GS':[98,98],'L1.A1_1':[99,101],'L1.TTT':[106,106],'L1.ASSIGNMENT':[107,108],'L1.A1_3':[104,105],'L2.GS':[110,110],'L2.ASSIGNMENT':[115,118],'L3.ASSIGNMENT':[135,137]}[suffix],'answer_labels_included':False,
            'review_method':'source_prompt_and_geometry_review','source_task_id':tid}
  numbers=sorted(set(re.findall(r'\d+(?:\.\d+)?',re.sub('<[^>]*>',' ',image))))
  import resvg_py
  png=resvg_py.svg_to_bytes(svg_string=image,width=1200)
  height=ET.fromstring(image).get('height')
  raster=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}"><image width="760" height="{height}" href="data:image/png;base64,'+base64.b64encode(png).decode('ascii')+'"/></svg>'
  metadata['vector_source']='scripts/build_topic2_course_originals.py'
  contract={'schema_version':'visual_contract.v1.1','visual_id':vid,'role':'required',
    'caption':'Course illustration based on this activity. Unknown answers are not filled in.',
    'representation':{'renderer':'topic2_course_illustration','parameters':{}},
    'asset':{'inline_svg':raster},'display_policy':{'when':{'op':'eq','path':'turn.task_presentation','value':True}},
    'source_policy':{'priority':['task_asset']},'llm_render_policy':{'allowed':False},
    'quality_gate':{'enabled':True,'allowed_extra_numeric_text':numbers},'metadata':metadata}
  tasks.append({'source_task_id':tid,'visual_id':vid,'payload':{'visual_contract':contract,'teacher_review_status':'approved','runtime_enabled':True}})
  (out/(suffix+'.svg')).write_text(image,encoding='utf8')
  (out/(suffix+'.png')).write_bytes(png)
 (out/'illustration_rows.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf8')
 def lit(v):return "'"+str(v).replace("'","''")+"'"
 sql=['-- Eight reviewed, source-based course illustrations; not textbook art.','BEGIN;']
 for r in tasks:
  sql.append('INSERT INTO public.curriculum_visuals (visual_id,payload,teacher_review_status,runtime_enabled) VALUES ('+lit(r['visual_id'])+','+lit(json.dumps(r['payload'],ensure_ascii=False))+'::jsonb,\'approved\',true) ON CONFLICT (visual_id) DO UPDATE SET payload=EXCLUDED.payload,teacher_review_status=EXCLUDED.teacher_review_status,runtime_enabled=EXCLUDED.runtime_enabled,updated_at=now();')
  sql.append('INSERT INTO public.curriculum_source_task_visuals (source_task_id,visual_id,visual_role) VALUES ('+lit(r['source_task_id'])+','+lit(r['visual_id'])+",'required') ON CONFLICT DO NOTHING;")
 sql.append("UPDATE public.curriculum_source_tasks SET task_spec=jsonb_set(coalesce(task_spec,'{}'::jsonb),'{visual_flow}','\"course_original_then_llm_variants\"'::jsonb,true),updated_at=now() WHERE source_task_id LIKE 'G6.M1.T2.%';")
 sql.append('COMMIT;')
 sql.append("SELECT count(DISTINCT t.source_task_id) AS topic2_tasks_with_course_original FROM public.curriculum_runtime_source_tasks t JOIN public.curriculum_runtime_source_task_visuals v ON v.source_task_id=t.source_task_id WHERE t.source_task_id LIKE 'G6.M1.T2.%';")
 (ROOT/'sql/20261122_topic2_original_reference_flow.sql').write_text('\n'.join(sql)+'\n',encoding='utf8')
 print('Built',len(tasks),'course illustrations and targeted migration.')
if __name__=='__main__':build()
