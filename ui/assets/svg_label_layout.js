(() => {
  function placeLabels() {
    const svg = document.querySelector('.viewport > svg, body > svg');
    if (!svg || !svg.viewBox.baseVal.width) return;
    const view = svg.viewBox.baseVal, inverse = svg.getCTM().inverse();
    const matrix = el => inverse.multiply(el.getCTM());
    const point = (m,x,y) => ({x:m.a*x+m.c*y+m.e,y:m.b*x+m.d*y+m.f});
    const box = el => {
      const b=el.getBBox(),m=matrix(el);
      const p=[point(m,b.x,b.y),point(m,b.x+b.width,b.y),point(m,b.x,b.y+b.height),point(m,b.x+b.width,b.y+b.height)];
      const x=Math.min(...p.map(v=>v.x)),y=Math.min(...p.map(v=>v.y));
      return {x,y,w:Math.max(...p.map(v=>v.x))-x,h:Math.max(...p.map(v=>v.y))-y};
    };
    const overlaps=(a,b,g=2)=>a.x<b.x+b.w+g&&b.x<a.x+a.w+g&&a.y<b.y+b.h+g&&b.y<a.y+a.h+g;
    const inside=b=>b.x>=view.x+2&&b.y>=view.y+2&&b.x+b.w<=view.x+view.width-2&&b.y+b.h<=view.y+view.height-2;
    // Exact line/box clipping, not overlap with a filled shape's bounding box.
    const crosses=(b,p,q)=>{
      let lo=0,hi=1,dx=q.x-p.x,dy=q.y-p.y;
      const a=[-dx,dx,-dy,dy],z=[p.x-b.x,b.x+b.w-p.x,p.y-b.y,b.y+b.h-p.y];
      for(let i=0;i<4;i++) {
        if(Math.abs(a[i])<1e-9){if(z[i]<0)return false;continue;}
        const t=z[i]/a[i];if(a[i]<0)lo=Math.max(lo,t);else hi=Math.min(hi,t);
        if(lo>hi)return false;
      }return true;
    };
    const texts=[...svg.querySelectorAll('text')];
    if(texts.length>80)return;
    const labels=texts.map(el=>({el,b:box(el)}));
    const edges=[];
    for(const el of svg.querySelectorAll('polygon,polyline,line')) {
      if(getComputedStyle(el).stroke==='none')continue;
      const m=matrix(el);
      if(el.tagName==='line') {
        const p=point(m,el.x1.baseVal.value,el.y1.baseVal.value),q=point(m,el.x2.baseVal.value,el.y2.baseVal.value);
        // Axes/grid lines pass under labels intentionally. Never shift their
        // tick values to escape a coordinate grid.
        if(Math.abs(p.x-q.x)>1e-6&&Math.abs(p.y-q.y)>1e-6)edges.push([p,q]);
      }else{
        const pts=Array.from({length:el.points.numberOfItems},(_,i)=>{const p=el.points.getItem(i);return point(m,p.x,p.y);});
        for(let i=1;i<pts.length;i++)edges.push([pts[i-1],pts[i]]);
        if(el.tagName==='polygon'&&pts.length)edges.push([pts[pts.length-1],pts[0]]);
      }
    }
    if(edges.length>240)return;
    for(const label of labels) {
      const {el,b}=label,text=(el.textContent||'').trim();
      if(text.length<2||/^[\s\d.+\-−/:%(),]+$/.test(text)||el.dataset.layout==='fixed'||el.dataset.localLabelShift)continue;
      const clear=c=>inside(c)&&!labels.some(other=>other!==label&&overlaps(c,other.b))&&!edges.some(([p,q])=>crosses(c,p,q));
      if(clear(b))continue;
      const font=parseFloat(getComputedStyle(el).fontSize),m=matrix(el);
      const step=font*Math.max(Math.hypot(m.a,m.b),Math.hypot(m.c,m.d));
      if(!Number.isFinite(step)||step<=0)continue;
      const limit=2*step,offsets=[0,-step/2,step/2,-step,step,-limit,limit];
      const candidates=[];
      for(const dx of offsets)for(const dy of offsets)candidates.push({x:b.x+dx,y:b.y+dy,w:b.w,h:b.h});
      for(const other of labels)if(other!==label&&overlaps(b,other.b)) {
        const o=other.b;
        candidates.push({x:b.x,y:o.y-b.h-3,w:b.w,h:b.h},{x:b.x,y:o.y+o.h+3,w:b.w,h:b.h},
          {x:o.x-b.w-3,y:b.y,w:b.w,h:b.h},{x:o.x+o.w+3,y:b.y,w:b.w,h:b.h});
      }
      candidates.sort((a,c)=>Math.hypot(a.x-b.x,a.y-b.y)-Math.hypot(c.x-b.x,c.y-b.y));
      const dest=candidates.find(c=>Math.hypot(c.x-b.x,c.y-b.y)<=limit&&clear(c));
      if(!dest)continue; // No safe nearby position: preserve the original label.
      const pm=matrix(el.parentNode).inverse(),dx=dest.x-b.x,dy=dest.y-b.y;
      const tx=pm.a*dx+pm.c*dy,ty=pm.b*dx+pm.d*dy;
      el.setAttribute('transform',`translate(${tx} ${ty}) ${(el.getAttribute('transform')||'')}`.trim());
      el.dataset.localLabelShift=JSON.stringify({dx,dy});label.b=dest;
    }
  }
  const ready=document.fonts ? document.fonts.ready : Promise.resolve();
  ready.then(()=>{try{placeLabels();}catch(e){/* Preserve the original on unsupported SVG. */}});
})();
