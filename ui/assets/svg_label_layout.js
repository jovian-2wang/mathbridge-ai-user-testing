/* Single presentation writer. Geometry is completed before this function runs.
 * IDs/relations come from the same Tutor response; no topic/text classifiers.
 */
(() => {
  const originals = new WeakMap();
  window.mathbridgePlaceLabels = function(svg) {
    const raw=svg?.getAttribute('data-scene-layout');
    if(!raw) {
      const result={status:'unverified',reason:'missing_ownership',shifted:0,unresolved:null};
      if(svg)svg.dataset.labelLayout=JSON.stringify(result);
      return result; // Historical drawings are never rearranged by guessed ownership.
    }
    const scene=JSON.parse(raw),NS=svg.namespaceURI;
    if(!originals.has(svg))originals.set(svg,{view:svg.getAttribute('viewBox'),
      transforms:new Map([...svg.querySelectorAll('*')].map(e=>[e,e.getAttribute('transform')]))});
    const baseline=originals.get(svg);
    const restore=()=>{for(const [e,t] of baseline.transforms){if(t===null)e.removeAttribute('transform');else e.setAttribute('transform',t);}
      for(const e of svg.querySelectorAll('[data-scene-leader]'))e.remove();svg.setAttribute('viewBox',baseline.view);};
    restore();
    const byId=new Map([...svg.querySelectorAll('[id]')].map(e=>[e.id,e]));
    const vb=svg.viewBox.baseVal,view={x:vb.x,y:vb.y,w:vb.width,h:vb.height};
    const mx=e=>svg.getCTM().inverse().multiply(e.getCTM());
    const pt=(m,p)=>({x:m.a*p.x+m.c*p.y+m.e,y:m.b*p.x+m.d*p.y+m.f});
    const bounds=e=>{const b=e.getBBox(),m=mx(e),p=[[b.x,b.y],[b.x+b.width,b.y],[b.x,b.y+b.height],[b.x+b.width,b.y+b.height]].map(([x,y])=>pt(m,{x,y}));
      const x=Math.min(...p.map(q=>q.x)),y=Math.min(...p.map(q=>q.y));return {x,y,w:Math.max(...p.map(q=>q.x))-x,h:Math.max(...p.map(q=>q.y))-y};};
    const center=b=>({x:b.x+b.w/2,y:b.y+b.h/2});
    const corners=b=>[{x:b.x,y:b.y},{x:b.x+b.w,y:b.y},{x:b.x,y:b.y+b.h},{x:b.x+b.w,y:b.y+b.h}];
    const overlap=(a,b,g=2)=>a.x<b.x+b.w+g&&b.x<a.x+a.w+g&&a.y<b.y+b.h+g&&b.y<a.y+a.h+g;
    const dist=(p,q)=>Math.hypot(p.x-q.x,p.y-q.y);
    const shifted=(b,x,y)=>({...b,x:b.x+x,y:b.y+y});
    const add=(p,q)=>({x:p.x+q.x,y:p.y+q.y});
    const cross=(a,b)=>a.x*b.y-a.y*b.x;
    const sub=(p,q)=>({x:p.x-q.x,y:p.y-q.y});
    const dot=(p,q)=>p.x*q.x+p.y*q.y;
    const norm=p=>{const d=Math.hypot(p.x,p.y);if(d<1e-8)throw Error('degenerate_anchor');return {x:p.x/d,y:p.y/d};};
    const visible=e=>!e.closest('defs,marker,clipPath,mask,symbol')&&getComputedStyle(e).display!=='none'&&getComputedStyle(e).visibility!=='hidden';
    const translate=(e,dx,dy)=>{const m=mx(e.parentElement).inverse(),t=baseline.transforms.get(e)||'';
      e.setAttribute('transform',`translate(${m.a*dx+m.c*dy} ${m.b*dx+m.d*dy}) ${t}`.trim());};
    const segmentHits=(b,p,q)=>{let lo=0,hi=1;const dx=q.x-p.x,dy=q.y-p.y;
      const aa=[-dx,dx,-dy,dy],zz=[p.x-b.x,b.x+b.w-p.x,p.y-b.y,b.y+b.h-p.y];
      for(let i=0;i<4;i++){if(Math.abs(aa[i])<1e-9){if(zz[i]<0)return false;continue;}const t=zz[i]/aa[i];if(aa[i]<0)lo=Math.max(lo,t);else hi=Math.min(hi,t);if(lo>hi)return false;}return true;};
    const shapeNodes=e=>[e,...e.querySelectorAll('path,line,polygon,polyline,rect,circle,ellipse')].filter(n=>visible(n)&&typeof n.getTotalLength==='function');
    const makeObstacles=group=>shapeNodes(group).map(e=>{const style=getComputedStyle(e),m=mx(e),b=bounds(e),edges=[];
      if(style.stroke!=='none'&&Number(style.strokeOpacity)!==0){const length=e.getTotalLength(),n=Math.min(512,Math.max(1,Math.ceil(length/3)));let p=pt(m,e.getPointAtLength(0));
        for(let i=1;i<=n;i++){const q=pt(m,e.getPointAtLength(length*i/n));edges.push([p,q]);p=q;}}
      const inverse=m.inverse(),filled=style.fill!=='none'&&style.fill!=='rgba(0, 0, 0, 0)'&&Number(style.fillOpacity)!==0;
      return {e,b,edges,gap:1+(parseFloat(style.strokeWidth)||0)*Math.max(Math.hypot(m.a,m.b),Math.hypot(m.c,m.d))/2,
        contains:p=>filled&&e.isPointInFill(new DOMPoint(...Object.values(pt(inverse,p)))),
        domain:p=>e.isPointInFill(new DOMPoint(...Object.values(pt(inverse,p))))};});
    const groups=scene.objects.map(s=>({...s,el:byId.get(s.target_id)})),groupMap=new Map(groups.map(g=>[g.target_id,g]));
    let labelMoves=0,groupMoves=0;
    const failures=[];
    try {
      if(groups.some(g=>!g.el))throw Error('missing_object');
      const labels=scene.labels.map(s=>({...s,el:byId.get(s.target_id),owner:byId.get(s.owner_id)}));
      if(labels.some(l=>!l.el||!l.owner))throw Error('missing_owner');
      for(const group of groups) {
        // Discrete glyph collections own member placement. Pack their actual
        // rendered extents in the declared frame before labels consume those
        // positions. This is never applied to measured/fraction geometry.
        if(group.el.getAttribute('data-scene-layout-mode')==='discrete_collection') {
          const frame=byId.get(group.el.getAttribute('data-scene-frame'));
          const units=[...group.el.querySelectorAll('[data-scene-unit="true"]')];
          if(!frame||!group.el.contains(frame)||!units.length||units.some(e=>e.contains(frame)||units.some(other=>other!==e&&e.contains(other))))throw Error('invalid_collection_ownership');
          if(labels.some(l=>units.some(u=>u.contains(l.el))&&['point','edge','angle'].includes(l.kind)))throw Error('measured_member_in_discrete_collection');
          const f=bounds(frame),boxes=units.map(bounds),w=Math.max(...boxes.map(b=>b.w)),h=Math.max(...boxes.map(b=>b.h)),gap=8;
          const candidates=[];
          for(let cols=1;cols<=units.length;cols++) {
            const rows=Math.ceil(units.length/cols),width=cols*w+(cols-1)*gap,height=rows*h+(rows-1)*gap;
            if(width>f.w-2*gap||height>f.h-2*gap)continue;
            const slots=boxes.map((b,i)=>({x:f.x+(f.w-width)/2+(i%cols)*(w+gap)+(w-b.w)/2,
              y:f.y+(f.h-height)/2+Math.floor(i/cols)*(h+gap)+(h-b.h)/2}));
            candidates.push({slots,cost:slots.reduce((sum,p,i)=>sum+Math.hypot(p.x-boxes[i].x,p.y-boxes[i].y),0)});
          }
          candidates.sort((a,b)=>a.cost-b.cost);
          if(!candidates.length)throw Error('collection_does_not_fit_owned_frame');
          units.forEach((e,i)=>{const p=candidates[0].slots[i],b=boxes[i];translate(e,p.x-b.x,p.y-b.y);});
        }
        const obs=makeObstacles(group.el),ls=labels.filter(l=>l.object_id===group.target_id),leaders=[];
        // Captions have an authored preference but no mathematical anchor.
        // Object mobility and label ownership are separate constraints.
        ls.sort((a,b)=>['fixed','angle','edge','inside','outside','point'].indexOf(a.kind)-['fixed','angle','edge','inside','outside','point'].indexOf(b.kind)||a.target_id.localeCompare(b.target_id));
        for(const l of ls) {
          const b=bounds(l.el),origin=center(b),font=parseFloat(getComputedStyle(l.el).fontSize)||16,m=mx(l.el),unit=font*Math.max(Math.hypot(m.a,m.b),Math.hypot(m.c,m.d));
          if(!b.w||!b.h)continue;
          const otherLabelBounds=ls.filter(o=>o!==l).map(o=>bounds(o.el));
          const anchors=(l.anchor||[]).map(([x,y])=>({x,y})),original=(l.original_anchor||[]).map(([x,y])=>({x,y}));
          const ownerShapes=obs.filter(o=>o.e===l.owner||l.owner.contains(o.e));
          // An object's membership includes its labels; its mathematical
          // boundary does not. Measuring the owning group here would include
          // this very label and turn "outside" into a self-referential move.
          const ownerBounds=()=>{
            if(!ownerShapes.length)throw Error('owner_has_no_geometry');
            const x=Math.min(...ownerShapes.map(o=>o.b.x)),y=Math.min(...ownerShapes.map(o=>o.b.y));
            return {x,y,w:Math.max(...ownerShapes.map(o=>o.b.x+o.b.w))-x,h:Math.max(...ownerShapes.map(o=>o.b.y+o.b.h))-y};
          };
          const inOwner=c=>corners(c).every(p=>ownerShapes.some(o=>o.domain(p)));
          let preferred=origin,valid=()=>true,options=[],rank=null;
          if(l.kind==='inside'){valid=inOwner;}
          if(l.kind==='outside'||l.kind==='fixed') {
            const ob=l.kind==='outside'?ownerBounds():b,pad=Math.max(3,unit*.35);
            if(l.kind==='outside')valid=c=>!overlap(c,ob,pad-1e-4);
            // The semantic owner may sit inside a larger physical object.
            // Solve clearance against actual obstacle frontiers, not just a
            // fixed ring next to the owner (which can lie inside its casing).
            // These are the same separating planes used for object placement.
            const xs=new Set([origin.x,ob.x+ob.w/2]),ys=new Set([origin.y,ob.y+ob.h/2]);
            const frontier=(r,g)=>{xs.add(r.x-b.w/2-g);xs.add(r.x+r.w+b.w/2+g);
              ys.add(r.y-b.h/2-g);ys.add(r.y+r.h+b.h/2+g);};
            frontier(ob,pad);
            for(const o of obs)frontier(o.b,o.gap+1);
            for(const r of otherLabelBounds)frontier(r,3);
            for(const x of xs)for(const y of ys)options.push({x,y});
          }
          if(l.kind==='point')preferred=add(origin,sub(anchors[0],original[0]));
          if(l.kind==='edge') {
            const a=anchors[0],v=sub(anchors[1],a),old=sub(original[1],original[0]),oldU=norm(old),u=norm(v),n={x:-u.y,y:u.x};
            const t=Math.max(0,Math.min(1,dot(sub(origin,original[0]),old)/dot(old,old))),anchor=add(a,{x:t*v.x,y:t*v.y});
            const d=cross(oldU,sub(origin,original[0]));
            preferred=add(anchor,{x:n.x*d,y:n.y*d});
            // The edge owns the projected anchor, not the authored side or a
            // finite offset ring. Solve along its normal using actual obstacle
            // extents; a changed solid can occupy the original label side.
            valid=c=>Math.abs(dot(sub(center(c),anchor),u))<1e-5;
            const offsets=new Set([d,0]);
            const frontier=(r,g)=>{const mid=dot(sub(center(r),anchor),n),
              extent=(Math.abs(n.x)*(r.w+b.w)+Math.abs(n.y)*(r.h+b.h))/2+g;
              offsets.add(mid-extent);offsets.add(mid+extent);};
            for(const o of obs)frontier(o.b,o.gap+1);
            for(const r of otherLabelBounds)frontier(r,3);
            options=[...offsets].map(k=>add(anchor,{x:n.x*k,y:n.y*k}));
          }
          if(l.kind==='angle') {
            const vertex=anchors[1],u=norm(sub(anchors[0],vertex)),v=norm(sub(anchors[2],vertex)),sign=cross(u,v)>0?1:-1;
            if(Math.abs(cross(u,v))<1e-7)throw Error('degenerate_angle');
            valid=c=>corners(c).every(p=>sign*cross(u,sub(p,vertex))>1&&sign*cross(sub(p,vertex),v)>1&&dist(p,vertex)<=dist(p,anchors[0])&&dist(p,vertex)<=dist(p,anchors[2]))&&inOwner(c);
            const bisector=norm(add(u,v)),radius=Math.max(unit,dist(origin,original[1]));preferred=add(vertex,{x:bisector.x*radius,y:bisector.y*radius});
            const maxRadius=Math.min(dist(anchors[0],vertex),dist(anchors[2],vertex));
            // If the initial label is outside its angle, proximity to that
            // vertex takes priority over proximity to the erroneous position.
            if(!valid(b))rank=c=>dist(center(c),vertex);
            else options.push(origin);
            for(const f of [.5,.35,.65,.2,.8]){const dir=norm({x:u.x*f+v.x*(1-f),y:u.y*f+v.y*(1-f)});
              for(let r=unit;r<=maxRadius;r+=unit*.5)options.push(add(vertex,{x:dir.x*r,y:dir.y*r}));}
          }
          if(!options.length) {
            options=[preferred];
            if(l.kind!=='fixed')for(const x of [0,-.5,.5,-1,1,-2,2,-3,3,-4,4,-6,6])for(const y of [0,-.5,.5,-1,1,-2,2,-3,3,-4,4,-6,6])options.push(add(preferred,{x:x*unit,y:y*unit}));
          }
          // A point annotation owns its connector as well as its text. Test
          // both as one candidate, before committing either position. Checking
          // a connector only after choosing the text can reject a clear layout
          // even when another candidate satisfies the very same relation.
          let calloutAnchor=l.kind==='point'?anchors[0]:null;
          const leader=c=>{
            if(!calloutAnchor||(l.kind==='point'&&dist(center(c),calloutAnchor)<=unit*1.5))return null;
            const a=calloutAnchor,q={x:Math.max(c.x,Math.min(a.x,c.x+c.w)),y:Math.max(c.y,Math.min(a.y,c.y+c.h))};
            return [a,q];
          };
          const clear=c=>valid(c)&&!otherLabelBounds.some(r=>overlap(c,r))
            &&!leaders.some(([a,q])=>segmentHits(c,a,q))
            &&!(leader(c)&&otherLabelBounds.some(r=>segmentHits(r,...leader(c))))&&!obs.some(o=>{
            if(o.edges.some(([p,q])=>segmentHits({x:c.x-o.gap,y:c.y-o.gap,w:c.w+2*o.gap,h:c.h+2*o.gap},p,q)))return true;
            return !(['inside','angle'].includes(l.kind)&&inOwner(c))&&!(o.e===l.owner||l.owner.contains(o.e))&&[...corners(c),center(c)].some(p=>o.contains(p));
          });
          const candidates=options.map(p=>shifted(b,p.x-origin.x,p.y-origin.y)).sort((a,c)=>rank?rank(a)-rank(c):dist(center(a),preferred)-dist(center(c),preferred));
          let dest=candidates.find(clear);
          if(!dest&&l.kind==='inside') {
            // A face caption owns a surface, not a font-sized patch within it.
            // If its complete text cannot fit, preserve that ownership with a
            // leader to an interior point. Mathematical angle labels keep
            // their strict angular domain and never use this alternative.
            calloutAnchor=ownerShapes.map(o=>center(o.b)).find(p=>ownerShapes.some(o=>o.domain(p)));
            if(calloutAnchor) {
              const ob=ownerBounds(),pad=Math.max(3,unit*.35),xs=new Set([origin.x,calloutAnchor.x]),ys=new Set([origin.y,calloutAnchor.y]);
              valid=c=>!overlap(c,ob,pad-1e-4);
              const frontier=(r,g)=>{xs.add(r.x-b.w/2-g);xs.add(r.x+r.w+b.w/2+g);ys.add(r.y-b.h/2-g);ys.add(r.y+r.h+b.h/2+g);};
              frontier(ob,pad);for(const o of obs)frontier(o.b,o.gap+1);for(const r of otherLabelBounds)frontier(r,3);
              const outside=[];for(const x of xs)for(const y of ys)outside.push(shifted(b,x-origin.x,y-origin.y));
              dest=outside.sort((a,c)=>dist(center(a),origin)-dist(center(c),origin)).find(clear);
            }
          }
          if(!dest){failures.push({label:l.target_id,owner:l.owner_id,reason:'no_owned_label_position'});continue;}
          const dx=dest.x-b.x,dy=dest.y-b.y;if(Math.hypot(dx,dy)>1e-7){translate(l.el,dx,dy);labelMoves++;}
          l.check=valid;
          // Point labels receive an explicit leader to their declared vertex.
          const connector=leader(dest);
          if(connector){
            const [a,q]=connector;leaders.push(connector);
            {const inv=mx(group.el).inverse(),p1=pt(inv,a),p2=pt(inv,q),line=document.createElementNS(NS,'line');
              for(const [k,v] of Object.entries({x1:p1.x,y1:p1.y,x2:p2.x,y2:p2.y,stroke:getComputedStyle(l.el).fill,'stroke-width':1,'data-scene-leader':l.target_id}))line.setAttribute(k,String(v));group.el.append(line);}
          }
        }
      }
      if(failures.length)throw Error('label_relations_unsatisfied');
      // Joint object placement: search translations from the authored rectangles
      // and actual obstacles. No predetermined rows, topics, scenes, or coordinates.
      const gap=6,items=groups.map(g=>({...g,b:bounds(g.el)}));
      const allowed=(a,b)=>a.overlap_with.includes(b.target_id)||b.overlap_with.includes(a.target_id);
      const compatible=(a,b)=>allowed(a,b)||!overlap(a.b,b.b,gap-1e-4);
      const fixed=items.filter(g=>g.mobility==='fixed').map(g=>({...g,dx:0,dy:0}));
      if(fixed.some((a,i)=>fixed.slice(i+1).some(b=>!compatible(a,b))))throw Error('fixed_objects_overlap');
      const movable=items.filter(g=>g.mobility==='translate').sort((a,b)=>b.b.w*b.b.h-a.b.w*a.b.h||a.target_id.localeCompare(b.target_id));
      let beam=[{placed:fixed,cost:0}];
      for(const item of movable) {
        const next=[];
        for(const state of beam) {
          const xs=new Set([0]),ys=new Set([0]);
          for(const other of state.placed){if(allowed(item,other))continue;
            xs.add(other.b.x-item.b.x-item.b.w-gap);xs.add(other.b.x+other.b.w-item.b.x+gap);
            ys.add(other.b.y-item.b.y-item.b.h-gap);ys.add(other.b.y+other.b.h-item.b.y+gap);}
          const choices=[];
          for(const dx of xs)for(const dy of ys) {
            const b=shifted(item.b,dx,dy),placed={...item,b,dx,dy};
            if(Math.abs(dx)>2*view.w||Math.abs(dy)>2*view.h||!state.placed.every(o=>compatible(placed,o)))continue;
            let cost=dx*dx+dy*dy;
            for(const o of state.placed){const initial=center(items.find(g=>g.target_id===o.target_id).b),now=center(o.b),a=center(item.b),c=center(b);
              if((a.x-initial.x)*(c.x-now.x)<0)cost+=view.w*view.w;
              if((a.y-initial.y)*(c.y-now.y)<0)cost+=view.h*view.h;}
            choices.push({placed:[...state.placed,placed],cost:state.cost+cost});
          }
          choices.sort((a,b)=>a.cost-b.cost);next.push(...choices.slice(0,12));
        }
        next.sort((a,b)=>a.cost-b.cost);beam=next.slice(0,20);
        if(!beam.length)throw Error('object_layout_unsatisfied');
      }
      const chosen=beam[0].placed;
      const variables=chosen.filter(g=>g.mobility==='translate'),index=new Map(variables.map((g,i)=>[g.target_id,i*2]));
      const constraints=[];
      for(let i=0;i<chosen.length;i++)for(let j=i+1;j<chosen.length;j++){
        const a=chosen[i],b=chosen[j];if(allowed(a,b))continue;
        const oa=items.find(g=>g.target_id===a.target_id).b,ob=items.find(g=>g.target_id===b.target_id).b;
        const choices=[];
        for(const [axis,size,k] of [['x','w',0],['y','h',1]]){
          if(a.b[axis]+a.b[size]+gap<=b.b[axis]+1e-4)choices.push({a,b,axis,size,k,oa,ob});
          if(b.b[axis]+b.b[size]+gap<=a.b[axis]+1e-4)choices.push({a:b,b:a,axis,size,k,oa:ob,ob:oa});
        }
        choices.sort((x,y)=>(x.oa[x.axis]+x.oa[x.size]+gap-x.ob[x.axis])-(y.oa[y.axis]+y.oa[y.size]+gap-y.ob[y.axis]));
        const c=choices[0];if(!c)throw Error('missing_separation');
        const coeff=[];if(index.has(c.a.target_id))coeff.push([index.get(c.a.target_id)+c.k,-1]);if(index.has(c.b.target_id))coeff.push([index.get(c.b.target_id)+c.k,1]);
        if(coeff.length)constraints.push({coeff,min:c.oa[c.axis]+c.oa[c.size]+gap-c.ob[c.axis],correction:0});
      }
      const solution=Array(variables.length*2).fill(0);
      // Dykstra projection gives the least combined displacement for these
      // separation choices. Neither object is frozen by paint/iteration order.
      for(let pass=0;pass<400;pass++){
        let change=0;
        for(const c of constraints){let value=0;for(const [k,v] of c.coeff){solution[k]+=v*c.correction;value+=v*solution[k];}
          const step=Math.max(0,(c.min-value)/c.coeff.length);for(const [k,v] of c.coeff)solution[k]+=v*step;
          change=Math.max(change,Math.abs(step+c.correction));c.correction=-step;}
        if(change<1e-7)break;
      }
      for(const item of chosen)if(index.has(item.target_id)){const i=index.get(item.target_id);item.dx=solution[i];item.dy=solution[i+1];}
      for(const item of chosen)if(Math.hypot(item.dx,item.dy)>1e-7){translate(item.el,item.dx,item.dy);groupMoves++;}
      // Verify the realized DOM, not the solver's proposed rectangles.
      const realized=groups.map(g=>({...g,b:bounds(g.el)}));
      if(realized.some((a,i)=>realized.slice(i+1).some(b=>!compatible(a,b))))throw Error('final_objects_overlap');
      for(const g of groups){const ls=labels.filter(l=>l.object_id===g.target_id),motion=chosen.find(c=>c.target_id===g.target_id);
        for(const l of ls){const b=bounds(l.el),local=shifted(b,-motion.dx,-motion.dy);
          if(l.check&&!l.check(local))throw Error('final_label_lost_owner');
          if(ls.some(o=>o!==l&&overlap(b,bounds(o.el))))throw Error('final_labels_overlap');}}
      const bb=realized.map(o=>o.b),x=Math.min(view.x,...bb.map(b=>b.x-gap)),y=Math.min(view.y,...bb.map(b=>b.y-gap));
      const w=Math.max(view.x+view.w,...bb.map(b=>b.x+b.w+gap))-x,h=Math.max(view.y+view.h,...bb.map(b=>b.y+b.h+gap))-y;
      if(w>3*view.w||h>3*view.h)throw Error('layout_exceeds_readable_extent');
      svg.setAttribute('viewBox',`${x} ${y} ${w} ${h}`);
      const bg=[...svg.children].find(e=>e.localName==='rect'&&Number(e.getAttribute('width'))>=view.w&&Number(e.getAttribute('height'))>=view.h);
      if(bg)svg.style.backgroundColor=getComputedStyle(bg).fill;
      const result={status:'verified',shifted:labelMoves,objects_shifted:groupMoves,unresolved:0,labels:labels.length};
      svg.dataset.labelLayout=JSON.stringify(result);return result;
    } catch(error) {
      restore();const result={status:'failed',shifted:0,objects_shifted:0,unresolved:failures.length||1,reason:String(error.message),failures};
      svg.dataset.labelLayout=JSON.stringify(result);return result;
    }
  };
})();
