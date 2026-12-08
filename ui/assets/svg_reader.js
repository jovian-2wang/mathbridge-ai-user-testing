(() => {
  const svg=document.querySelector('svg'), viewport=document.querySelector('.viewport');
  if(!svg || !viewport)return;
  let reading=false;
  function fit(){
    const v=svg.viewBox.baseVal;
    if(!(v.width>0 && v.height>0))return;
    const available=Math.max(100,innerHeight-document.querySelector('.controls').offsetHeight-8);
    viewport.style.height=available+'px';
    const w=Math.max(80,viewport.clientWidth-18), h=Math.max(80,available-18);
    const overview=Math.min(w/v.width,h/v.height);
    const fonts=[...svg.querySelectorAll('text')].map(e=>parseFloat(getComputedStyle(e).fontSize)).filter(v=>v>0);
    const readable=fonts.length ? Math.max(1,16/Math.min(...fonts)) : 1.5;
    const scale=reading ? Math.max(overview,Math.min(3,readable)) : overview;
    svg.style.width=(v.width*scale)+'px';svg.style.height=(v.height*scale)+'px';
    document.getElementById('whole').setAttribute('aria-pressed',String(!reading));
    document.getElementById('read').setAttribute('aria-pressed',String(reading));
  }
  document.getElementById('whole').onclick=()=>{reading=false;fit();viewport.scrollTo(0,0);};
  document.getElementById('read').onclick=()=>{reading=true;fit();};
  addEventListener('resize',fit);
  (document.fonts ? document.fonts.ready : Promise.resolve()).then(fit);
})();
