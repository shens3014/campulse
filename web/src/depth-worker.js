import {pipeline,RawImage,env} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2';
env.backends.onnx.wasm.numThreads=1;
let estimator;
self.onmessage=async({data:m})=>{
  try{
    if(m.type==='load'){
      estimator=await pipeline('depth-estimation','onnx-community/depth-anything-v2-small',{device:'wasm',dtype:'q8'});
      self.postMessage({id:m.id,ok:true});
    }else{
      const r=await estimator(new RawImage(new Uint8ClampedArray(m.pixels),m.width,m.height,4));
      const t=r.predicted_depth;
      self.postMessage({id:m.id,ok:true,data:Float32Array.from(t.data),dims:t.dims});
    }
  }catch(e){self.postMessage({id:m.id,ok:false,error:String(e)});}
};
