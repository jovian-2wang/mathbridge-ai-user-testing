/* Run after producing fixture JSON: node tests/scene_layout_browser.cjs IN OUT.
   Browser calls are local; requests are aborted. No model/network call is used. */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {chromium}=require('playwright');
(async()=>{
 const input=JSON.parse(fs.readFileSync(process.argv[2])),out=process.argv[3];fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
 const page=await browser.newPage(),rows=[];await page.route('**/*',r=>r.abort());
 const js=fs.readFileSync(path.join(__dirname,'../ui/assets/svg_label_layout.js'),'utf8');
 for(const viewport of [1080,390])for(const c of input){
  await page.setViewportSize({width:viewport,height:820});
  await page.setContent('<style>body{margin:12px;background:white}svg{width:100%;height:auto;display:block;overflow:visible}text{font-family:Arial,sans-serif}</style>'+c.svg);
  await page.evaluate(()=>document.fonts.ready);await page.addScriptTag({content:js});
  const result=await page.evaluate(()=>{
   const svg=document.querySelector('svg'),before=svg.outerHTML;
   const geometry=()=>[...svg.querySelectorAll('path,line,polygon,polyline,rect,circle,ellipse')].filter(e=>!e.hasAttribute('data-scene-leader')).map(e=>[e.tagName,[...e.attributes].map(a=>[a.name,a.value])]);
   const attributes=geometry();const r=window.mathbridgePlaceLabels(svg),once=svg.outerHTML;
   const mathUnchanged=JSON.stringify(attributes)===JSON.stringify(geometry());
   window.mathbridgePlaceLabels(svg);const twice=svg.outerHTML;
   const pts=[...svg.querySelectorAll('text')].map(e=>{const b=e.getBBox(),m=svg.getCTM().inverse().multiply(e.getCTM()),p=new DOMPoint(b.x+b.width/2,b.y+b.height/2).matrixTransform(m);return {id:e.id,text:e.textContent,x:p.x,y:p.y};});
   return {...r,mathUnchanged,idempotent:once===twice,svg:once,before,labels:pts};
  });
  try{assert.equal(result.status,c.status,c.name);assert.ok(result.mathUnchanged,c.name+' mutated mathematical geometry');assert.ok(result.idempotent,c.name+' accumulated layout transforms');
   if(c.edgeLabel){const l=result.labels.find(l=>l.id===c.edgeLabel);assert.ok(Math.abs(l.x-c.edgeX)<1e-4,'tick label moved along axis');}
  }catch(e){result.assertion=String(e);}
  const stem=c.name+'-'+viewport;if(c.capture||result.assertion){fs.writeFileSync(path.join(out,stem+'.svg'),result.svg);await page.locator('svg').screenshot({path:path.join(out,stem+'.png')});}
  delete result.svg;delete result.before;rows.push({case:c.name,viewport,...result});
 }
 await browser.close();fs.writeFileSync(path.join(out,'results.json'),JSON.stringify(rows,null,2));
 const failed=rows.filter(r=>r.assertion);console.log(JSON.stringify({cases:rows.length,passed:rows.length-failed.length,failed},null,2));if(failed.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1;});
