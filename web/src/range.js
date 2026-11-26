/** Guided, unitless head/shoulder scale comparison. No absolute ranging. */
export function rangeFeatures(p) {
  const valid=i=>p?.[i] && p[i].visibility>=.75 && Number.isFinite(p[i].x) && Number.isFinite(p[i].y) && p[i].x>0 && p[i].x<1 && p[i].y>0 && p[i].y<1;
  if(![0,7,8,11,12].every(valid))return null;
  const shoulder=Math.abs(p[11].x-p[12].x),head=Math.abs(p[7].x-p[8].x);
  if(shoulder<.12 || head<.04 || Math.abs(p[11].y-p[12].y)>shoulder*.18)return null;
  if(Math.abs(p[0].x-(p[7].x+p[8].x)/2)>head*.25)return null;
  return {head,shoulder};
}
export function guideReady(p) {
  const f=rangeFeatures(p);if(!f)return false;
  return Math.abs((p[7].x+p[8].x)/2-.5)<.09 && p[0].y>.16 && p[0].y<.45 && f.head>=.12 && f.head<=.28 && Math.abs((p[11].x+p[12].x)/2-.5)<.12 && (p[11].y+p[12].y)/2>.42 && (p[11].y+p[12].y)/2<.78;
}
export function compareScale(base,f,personal=null){
  const head=f.head/base.head,body=f.shoulder/base.shoulder,relative=head/body;
  let label='接近参考姿态';
  if (personal && (head > 1.04 || body > 1.04)) {
    const distances = personal.map(ref => Math.hypot(head-ref.head, body-ref.body));
    const separation = Math.hypot(personal[0].head-personal[1].head, personal[0].body-personal[1].body);
    if (Math.min(...distances) <= Math.max(0.04, separation * 0.55)) {
      return { label: distances[0] < distances[1] ? '整体靠近' : '头部相对靠近（疑似）', head, body, relative };
    }
  }
  if(relative>1.10)label='头部相对靠近（疑似）';
  else if(head>1.08 && body>1.08)label='整体靠近';
  else if(head<.92 && body<.92)label='整体远离';
  else if(relative<.90)label='头部相对远离';
  return {label,head,body,relative};
}
// Assumptions only: 65-degree horizontal FOV, 15 cm ear span, 40 cm shoulder span.
// These are configurable engineering defaults, not personalized measurements.
export function roughRange(f, fov=65, headWidth=15, shoulderWidth=40){
  if(!f || !Number.isFinite(f.head) || !Number.isFinite(f.shoulder) || f.head<=0 || f.shoulder<=0 || fov<=0 || fov>=180)return null;
  const focal=1/(2*Math.tan(fov*Math.PI/360));
  return {head:headWidth*focal/f.head,torso:shoulderWidth*focal/f.shoulder};
}
export function setupRange(video,getPose,isRunning){
  let base=null,samples=[],last=0,since=null;
  const status=document.getElementById('rangeStatus'),layer=document.getElementById('rangeLabels');
  const action = document.getElementById('actionCalibrate'), hint = document.getElementById('actionHint');
  const calibrate = document.getElementById('rangeCalibrate');
  // Module may be commented out in the page; keep a no-op so startup still works.
  if (!status || !layer || !action || !hint || !calibrate) {
    return { reset(){}, render(){} };
  }
  let personal = null, whole = null, stage = null, capture = [], lastFrame = null;
  const resetAction = () => {
    personal = null; whole = null; stage = null; capture = []; lastFrame = null;
    action.disabled = true; action.textContent = '个人动作校准';
    hint.textContent = '自然姿态参考建立后可校准整体靠近与单独伸头。';
  };
  action.onclick = () => {
    if (!base || !isRunning()) return;
    stage = whole ? 'head' : 'whole';
    capture = [];
    action.disabled = true;
    hint.textContent = stage === 'whole' ? '请上身和头部一起靠近，保持 1.5 秒。' : '请双肩回到参考位置，仅向前伸头，保持 1.5 秒。';
  };
  function collectAction(f, now) {
    if (!stage) return;
    if (!f || (lastFrame != null && now-lastFrame > 600)) capture = [];
    lastFrame = now;
    if (!f) return;
    const head = f.head/base.head, body = f.shoulder/base.shoulder;
    const moved = stage === 'whole' ? body > 1.06 && head > 1.06 : head/body > 1.05 && Math.abs(body-1) < 0.08;
    if (!moved) { capture = []; return; }
    capture.push({head,body,now});
    if (['head','body'].some(k => Math.max(...capture.map(s=>s[k]))-Math.min(...capture.map(s=>s[k])) > 0.06)) {
      capture = []; return;
    }
    if (now-capture[0].now < 1500) return;
    const mean = k => capture.reduce((sum,s)=>sum+s[k],0)/capture.length;
    const ref = {head:mean('head'),body:mean('body')};
    if (stage === 'whole') {
      whole = ref; action.textContent = '采集单独伸头'; hint.textContent = '已记录整体靠近。恢复自然坐姿，再点击采集单独伸头。';
    } else if (Math.hypot(ref.head-whole.head, ref.body-whole.body) < 0.08) {
      hint.textContent = '两种动作过于接近，请保持肩膀位置，再试单独伸头。';
    } else {
      personal = [whole,ref]; whole = null; action.textContent = '重新校准动作';
      hint.textContent = '个人动作参考已启用。可再次尝试两个动作检查结果。';
    }
    capture = []; stage = null; action.disabled = false;
  }
  const restart=()=>{resetAction();base=null;samples=[];last=0;since=null;layer.replaceChildren();status.textContent='请正对镜头，双肩入镜，保持自然坐姿';};
  calibrate.onclick=restart;
  return {reset:restart,render(){
    // No on-video overlays: head ROI guide, shoulder guide, and cm distance tags are off.
    layer.replaceChildren();
    if(!isRunning())return;
    const p=getPose(),f=rangeFeatures(p),now=performance.now();
    collectAction(f,now);
    let message;
    if(!f){samples=[];since=null;message='暂停判断：请正对镜头，露出双耳和双肩';}
    else if(!base){
      if(!guideReady(p)){samples=[];message='请居中正对镜头；适当调整坐距和镜头角度';}
      else if(now-last>=180){last=now;samples.push({...f,t:now});
        if(samples.length>20)samples.shift();
        const stable=['head','shoulder'].every(k=>Math.max(...samples.map(s=>s[k]))/Math.min(...samples.map(s=>s[k]))<1.08);
        if(!stable){samples=[];message='校准时请保持稳定，使用自然舒适的坐姿';}
        else if(samples.length>=15 && now-samples[0].t>=2800){const median=k=>samples.map(s=>s[k]).sort((a,b)=>a-b)[Math.floor(samples.length/2)];base={head:median('head'),shoulder:median('shoulder')};action.disabled=false;message='参考姿态已建立';}
        else message=`位置合适，保持稳定 ${Math.min(3,(now-samples[0].t)/1000).toFixed(1)} / 3 秒`;
      }
    }else{
      const c=compareScale(base,f,personal);
      if(c.label==='头部相对靠近（疑似）'){if(since==null)since=now;}else since=null;
      message=`${c.label}${since!=null?` · 持续 ${Math.floor((now-since)/1000)} 秒`:''} · 头/肩相对尺寸变化 ${((c.relative-1)*100).toFixed(0)}%`;
      if(since!=null && now-since>=10000)message+=' · 可调整屏幕位置，回到舒适坐姿';
    }
    if(message)status.textContent=message;
  }};
}
