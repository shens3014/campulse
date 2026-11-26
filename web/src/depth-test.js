import {regionMedian,depthRegions,contrast} from './depth-metrics.js';
export function setupDepthTest(video,getPose,isRunning) {
  const button=document.getElementById('depthStart'),calibrate=document.getElementById('depthCalibrate'),value=document.getElementById('depthValue'),hint=document.getElementById('depthHint');
  const markers=document.getElementById('depthMarkers');
  // Module may be commented out in the page; keep a no-op so startup still works.
  if (!button || !calibrate || !value || !hint) {
    return { render(){}, reset(){ markers?.replaceChildren(); } };
  }
  let latest=null;
  let worker=null,enabled=false,busy=false,loading=false,epoch=0,base=null,samples=[],wantCalibration=false;
  let sequence=0;
  const pending=new Map();
  function request(payload){return new Promise((resolve,reject)=>{
    const id=++sequence;
    const timeout=setTimeout(()=>{pending.delete(id);reject(new Error('深度处理超时，请刷新页面重试'));},180000);
    pending.set(id,{resolve,reject,timeout});
    worker.postMessage({...payload,id});
  });}
  function createWorker(){
    worker=new Worker(new URL('./depth-worker.js',import.meta.url),{type:'module'});
    worker.onmessage=({data:m})=>{const p=pending.get(m.id);if(!p)return;clearTimeout(p.timeout);pending.delete(m.id);m.ok?p.resolve(m):p.reject(new Error(m.error));};
    worker.onerror=()=>{for(const p of pending.values()){clearTimeout(p.timeout);p.reject(new Error('深度后台线程失败'));}pending.clear();worker.terminate();worker=null;};
  }
  const canvas=document.createElement('canvas');canvas.width=448;canvas.height=336;
  calibrate.onclick=()=>{base=null;samples=[];wantCalibration=true;hint.textContent='自然坐直，采集 5 个有效样本作为参考';};
  button.onclick=async()=>{
    if(loading)return;
    if(enabled){enabled=false;epoch++;button.textContent='开启深度实验';calibrate.disabled=true;value.textContent='已停止';latest=null;markers.replaceChildren();return;}
    loading=true;button.disabled=true;
    try {
      if(!worker){
        hint.textContent='首次下载深度模型，请等待；画面不会上传';
        createWorker();
        try { await request({type:'load'}); } catch(e) { worker?.terminate(); worker=null; throw e; }
      }
      enabled=true;epoch++;button.textContent='停止深度实验';calibrate.disabled=false;value.textContent='等待画面';hint.textContent='开启摄像头并保持正面，露出上胸；点击校准';
    }catch(e){console.error(e);value.textContent='加载失败';hint.textContent='检查网络或浏览器支持后重试';}
    finally{loading=false;button.disabled=false;}
  };
  async function tick(){
    if(!enabled||busy)return;
    if(!isRunning()||video.readyState<2){value.textContent='等待摄像头';samples=[];return;}
    const regions=depthRegions(getPose());
    if(!regions){latest=null;markers.replaceChildren();value.textContent='无法判断';hint.textContent='请正对镜头并露出双肩和上胸';samples=[];return;}
    busy=true;const token=epoch;
    try {
      // Snapshot both the input image and the regions before asynchronous inference.
      canvas.height=Math.round(canvas.width*video.videoHeight/video.videoWidth);
      const c=canvas.getContext('2d');c.drawImage(video,0,0,canvas.width,canvas.height);
      const frame=c.getImageData(0,0,canvas.width,canvas.height);
      const result=await request({type:"infer",pixels:frame.data.buffer,width:frame.width,height:frame.height});
      if(token!==epoch||!enabled||!isRunning())return;
      const d=result.dims,w=d[d.length-1],h=d[d.length-2];
      const face=regionMedian(result.data,w,h,regions.face),chest=regionMedian(result.data,w,h,regions.chest);
      const score=face==null||chest==null?null:contrast(face,chest);
      if(score==null){latest=null;markers.replaceChildren();value.textContent='区域无效';samples=[];return;}
      if(wantCalibration){samples.push(score);if(samples.length>=5){samples.sort((a,b)=>a-b);base=samples[2];samples=[];wantCalibration=false;}}
      value.textContent=base==null?`相对深度 ${score.toFixed(3)}（无单位）`:`相对参考 ${((score-base)*100).toFixed(1)}（无单位）`;
      hint.textContent=wantCalibration?`正在校准 ${samples.length}/5`:'无单位实验值，增大表示模型估计的脸部相对更近；并非厘米或头前倾诊断。分别尝试伸头、整体靠近和转头。';
      latest={face,chest,at:performance.now()};

    }catch(e){console.error(e);value.textContent='推理失败';hint.textContent='可停止实验后重试';}finally{busy=false;}
  }
  setInterval(tick,500);
  return {render(){
    markers.replaceChildren();
    if(!enabled || !isRunning())return;
    const regions=depthRegions(getPose());
    if(!regions)return;
    const rect=video.getBoundingClientRect(),scale=Math.min(rect.width/video.videoWidth,rect.height/video.videoHeight);
    const ox=(rect.width-video.videoWidth*scale)/2,oy=(rect.height-video.videoHeight*scale)/2;
    for(const [name,box] of Object.entries(regions)){
      const label=document.createElement('div');label.className='depth-marker '+name;
      // Mirror coordinates with the video; keep text readable.
      label.style.left=`${ox+(1-box[2])*video.videoWidth*scale}px`;
      label.style.top=`${oy+box[1]*video.videoHeight*scale}px`;
      label.style.width=`${(box[2]-box[0])*video.videoWidth*scale}px`;
      label.style.height=`${(box[3]-box[1])*video.videoHeight*scale}px`;
      const text=document.createElement('span');
      const fresh=latest && performance.now()-latest.at<5000;
      text.textContent=(name==='face'?'头部':'上胸')+'：相对深度'+(fresh?` · 相对深度 ${latest[name].toFixed(2)}`:' · 等待深度');
      label.append(text);markers.append(label);
    }
  },reset(){epoch++;base=null;samples=[];wantCalibration=false;value.textContent='等待新会话';latest=null;markers.replaceChildren();}};
}
